"""9장 starter 기반 입실 거절 여행객 숙소 재예약 멀티 에이전트. 실행 방법은 README 참조.

[변경] 분석→(이관|조건 확인 반복)→조사→숙소 검색→작성→숙소 선택→예약 동의→가상 예약.
감정 분석은 추정이며 말투·안내 순서에만 쓰고, 가격·잔여 객실·환불 조건 판단에는 쓰지 않음.
"""
import argparse
import asyncio
import json
from contextlib import asynccontextmanager
from datetime import datetime, timezone
from time import perf_counter
from typing import Literal
from uuid import uuid4

from dotenv import load_dotenv
from langchain.agents import create_agent
from langchain.mcp import MCPAdapter
from langchain.tools import tool
from langchain_core.callbacks import AsyncCallbackHandler
from langchain_core.runnables import RunnableLambda
from langchain_google_genai import ChatGoogleGenerativeAI
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import Command, interrupt
from pydantic import Field, create_model
from typing_extensions import TypedDict

import config
from rag_tools import search_policy

CONDITIONS = ["location", "check_in", "nights", "guests", "budget"]  # [변경] 숙소 검색에 필요한 조건


class State(TypedDict):
    message: str
    emotion: str
    uncertain: bool
    emotion_evidence: str
    intensity: int        # [변경] 감정 강도 1~5 (6장)
    handoff: bool
    style: str
    rebook: bool          # [변경] 대체 숙소가 필요한가
    prev: dict            # [변경] 같은 실행의 앞 상담 조건(이어지는 질문에서 다시 묻지 않음)
    booking_id: str       # [변경] 기존(거절된) 예약번호
    booking_ok: bool      # [변경] 입실 거절 예약을 사용자가 확인했는가
    booking_info: str     # [변경] 코드가 이미 조회·확인한 예약 정보(조사 감독이 다시 조회하지 않게)
    order: str            # [변경] 가까운 순 / 싼 순
    next_message: str     # [변경] 숙소 번호 대신 들어온 새 질문
    empathy: str          # [변경] 사용자의 가장 최근 말에 대한 공감 한 문장
    other_member: bool    # [변경] 다른 사람(친구·다른 회원)의 예약을 보여 달라는 요청
    booked: str           # [변경] 이 대화에서 이미 만든 새 예약번호(VB-…). 있으면 숙소를 다시 추천하지 않음
    refund_q: bool        # [변경] 환불을 묻는 말인가
    carried: list         # [변경] 이번 말에 없어 앞 상담에서 가져온 검색 조건
    new_search: bool      # [변경] 날짜가 바뀌었거나 예약을 마친 뒤의 새 숙소 찾기인가
    cond_ok: bool         # [변경] 가져온 조건을 사용자에게 확인했는가
    cond_changed: bool    # [변경] 확인 질문에 새 조건을 말했는가(다시 분석)
    mailed: bool          # [변경] 환불 상담 요약 메일을 이미 보냈는가(같은 대화에서 다시 묻지 않음)
    follow: bool          # [변경] 같은 대화의 이어지는 질문(앞에서 공감·환불 안내를 이미 함)
    shown: str            # [변경] 이번 상담에서 이미 화면에 보여 준 공감 문장(작성 담당이 반복하지 않게)
    location: str         # [변경] 이하 검색 조건
    check_in: str
    nights: int
    guests: int
    budget: int
    tries: int            # [변경] 조건 질문 횟수
    retries: int          # [변경] 만실로 다시 검색한 횟수
    note: str
    facts: str
    options: list         # [변경] 서버가 돌려준 숙소 후보
    choice: str
    quote: dict
    consent: bool
    asks: int             # [변경] 동의 확인 질문 횟수
    booking: dict
    request_id: str
    reply: str
    status: str


class Log(AsyncCallbackHandler):
    """모델의 설명이 아닌 실행 이벤트 기록. 모의/실제 호출은 첫 이벤트로 구분."""
    def __init__(self, path=None):
        self.path = path
        self.events = []
        self.started = {}

    def emit(self, event, **fields):
        row = {"event": event, **fields}
        self.events.append(row)
        print(json.dumps(row, ensure_ascii=False, default=str))
        if self.path:
            with self.path.open("a", encoding="utf-8") as f:
                f.write(json.dumps(row, ensure_ascii=False, default=str) + "\n")

    async def on_tool_start(self, serialized, input_str, *, run_id, **kwargs):
        self.started[str(run_id)] = perf_counter()
        self.emit("tool_start", call_id=str(run_id), name=(serialized or {}).get("name"), arguments=input_str)

    async def on_tool_end(self, output, *, run_id, **kwargs):
        started = self.started.pop(str(run_id), perf_counter())
        content = getattr(output, "content", output)
        self.emit("tool_end", call_id=str(run_id), seconds=round(perf_counter()-started, 3), result=str(content))

    async def on_tool_error(self, error, *, run_id, **kwargs):
        self.started.pop(str(run_id), None)
        # 오류 전체에 비밀정보가 포함될 수 있으므로 타입만 기록.
        self.emit("tool_error", call_id=str(run_id), error_type=type(error).__name__)


def missing(s):
    return [k for k in CONDITIONS if not s.get(k)]


def options_text(options):
    """[변경] 서버 값을 그대로 번호 목록으로 표시. 모델이 숙소·가격을 다시 쓰지 않게 함."""
    return "\n".join(
        f"{i}) {o['name']} | {o['minutes']}분 거리 | 총 {o['total_price']}원({o['nights']}박) | "
        f"입실 {o['check_in_time']} | {o['rule']} | 취소: {o['cancel']}"
        for i, o in enumerate(options, 1)) + "\n(가상 데이터 기준)"


def lead(empathy):
    """[변경] 공감 한 문장을 안내 앞에 붙임. 감정 표현이 없으면 붙이지 않음."""
    return empathy + "\n" if empathy else ""


def build_graph(analyzer, investigate, writer, judge, call, log):
    """분석·조사·작성·동의 판단(judge)·서버 호출(call)을 인자로 받아 실제 모델 없이 흐름을 시험할 수 있음."""
    async def analyze(s):
        start = perf_counter()
        r = await analyzer.ainvoke(s["message"])
        if r.emotion not in config.STYLE_RULES:
            raise ValueError("분석 감정에 대응하는 STYLE_RULES가 없음")
        style = config.UNCERTAIN_STYLE if r.uncertain else config.STYLE_RULES[r.emotion]
        if r.emotion != "중립" and not r.uncertain:  # [변경] 강도·문장부호 단서에 따라 응대 무게 조절
            style += " " + config.INTENSITY_RULES["강함" if r.intensity >= 4 else "약함" if r.intensity <= 2 else "보통"]
            if r.evidence.strip() and [c for c in r.evidence if c not in " !.?…~"] == []:  # 단서가 문장부호뿐
                style += " " + config.MARK_ONLY_RULE
        values = dict(emotion=r.emotion, uncertain=r.uncertain, emotion_evidence=r.evidence, intensity=r.intensity,
                      handoff=r.handoff, style=style, rebook=not r.no_stay, booking_id=r.booking_id,  # [변경] 숙소가 필요 없다고 하지 않으면 먼저 제안
                      location=r.location if r.location in config.PLACES else "",
                      check_in=r.check_in, nights=r.nights, guests=r.guests, budget=r.budget,
                      order=r.order, booking_ok=r.booking_id != "", booking_info="", booked="", mailed=False,
                      empathy=r.empathy if r.emotion != "중립" or r.uncertain else "",  # [변경] 중립이면 공감 문장을 붙이지 않음(응대 지침과 일치)
                      other_member=r.other_member, refund_q=r.refund_q, follow=s.get("prev", {}).get("booking_id", "") != "")
        prev = s.get("prev", {})
        carried = []
        for k in CONDITIONS + ["booking_id", "booking_ok", "booking_info", "booked", "mailed"]:  # [변경] 이어지는 질문: 말하지 않은 조건은 앞 상담 값을 씀
            if not values[k] and prev.get(k):
                values[k] = prev[k]
                if k in CONDITIONS and k != "check_in":
                    carried.append(k)
        values["carried"] = carried  # [변경] 새 숙소 찾기에서 앞 조건을 그대로 쓸지 사용자에게 확인하기 위함
        values["new_search"] = values["check_in"] != prev.get("check_in", values["check_in"]) or prev.get("booked", "") != ""
        if values["booked"]:  # [변경] 새 숙소 예약을 마쳤으면 숙소·가격을 직접 물을 때만 다시 검색
            values["rebook"] = r.ask_stay
        if not values["booking_id"]:  # [변경] 예약번호를 말하지 않으면 로그인 회원의 예약 목록에서 입실 거절 건을 찾음(확인은 다음 단계)
            for b in (await call("list_bookings", customer_id=config.MEMBER))["bookings"]:
                if "입실 거절" in b["status"]:
                    values["booking_id"] = b["booking_id"]
        if not values["location"] and values["booking_id"]:  # [변경] 위치가 없으면 거절된 숙소 위치를 사용
            values["location"] = (await call("get_booking", booking_id=values["booking_id"])).get("area", "")
        log.emit("analysis", seconds=round(perf_counter()-start, 3), **values)
        return values

    async def handoff(s):
        log.emit("node", name="handoff")
        return {"status": "handoff", "reply": lead(s.get("empathy")) + (
            f"자동 판단을 보류합니다. 담당자 확인이 필요한 내용이므로 {config.CONTACT}로 문의해 주세요.\n"
            f"[상담용 요약] 예약번호: {s.get('booking_id') or '미확인'} / 요청: {s['message'][:80]}\n"
            "이 시제품은 고객센터와 연결되어 있지 않아 문의가 접수되지 않았습니다.")}

    async def privacy(s):  # [변경] 다른 회원의 예약은 보여 주지 않음(ch9 SESSION_CUSTOMER 원칙을 대화에서도 안내)
        log.emit("node", name="privacy")
        return {"status": "other_member", "reply": lead(s.get("empathy")) + (
            "다른 분의 예약은 개인정보 보호를 위해 조회할 수 없어요. 이 도우미는 로그인한 본인 예약만 확인합니다.\n"
            f"친구분은 본인 앱 계정에서 확인하시거나 {config.CONTACT}로 직접 문의하시면 됩니다.")}

    async def refund_info(s):  # [변경] 이어지는 환불 질문은 조사·작성 없이 정해진 두 문장으로 짧게(환불 판단은 담당자 몫)
        log.emit("node", name="refund_info")
        if s.get("mailed"):
            text = ("환불 여부와 금액은 앱 고객센터 담당자만 판단할 수 있어서 제가 직접 처리해 드릴 수는 없어요.\n"
                    "상담 요약은 이미 담당자에게 메일로 보내 드렸으니(가상), 급하시면 NOL 고객센터(전화 1644-1346)로 바로 문의해 주세요.")
        else:
            text = ("환불 여부와 금액은 앱 고객센터 담당자만 판단할 수 있어서 저는 대신 숙소 재예약을 돕고 있어요.\n"
                    f"환불은 예약번호 {s.get('booking_id') or '(예약번호)'}로 {config.CONTACT}에 문의해 주세요.")
        return {"status": "refund_info", "reply": lead(s.get("empathy")) + text}

    async def check_booking(s):  # [변경] 6장 D interrupt: 찾은 예약이 거절된 예약이 맞는지 사용자에게 확인
        b = await call("get_booking", booking_id=s["booking_id"])
        if "error" in b:
            return {"booking_id": "", "booking_ok": True}
        answer = interrupt({"question": lead(s.get("empathy")) + (  # [변경] 먼저 감정에 반응한 뒤 확인
            f"입실을 거절당한 예약이 이 예약이 맞나요?\n{b['stay_name']} | {b['area']} | {b['check_in_date']}부터 "
            f"{b['nights']}박 {b['guests']}명 | 결제 {b['paid']}원 (예약번호 {b['booking_id']})")})
        r = await judge.ainvoke(answer)
        log.emit("booking_check", answer=answer, decision=r.decision, evidence=r.evidence, empathy=r.empathy)
        if r.decision == "거절":  # [변경] 분명히 아니라고 할 때만 멈춤. 하소연이 섞인 답("맞아... 어떡해")은 진행(예약은 뒤에서 다시 동의받음)
            return {"booking_ok": False, "status": "booking_unconfirmed", "empathy": r.empathy, "reply": lead(r.empathy) + (
                "다른 예약이라면 예약번호(B로 시작)와 함께 다시 말씀해 주세요. 본인 예약만 조회할 수 있습니다.")}
        return {"booking_ok": True, "shown": s.get("empathy", ""), "empathy": r.empathy or s.get("empathy", ""),  # [변경] 감정 없는 확인 답("응")이면 앞 공감 여부를 그대로 따름
                "booking_info": f"{b['stay_name']} | {b['area']} | {b['check_in_date']}부터 {b['nights']}박 {b['guests']}명 | 결제 {b['paid']}원 | 상태: {b['status']}", "message": s["message"] + "\n[추가 답변] " + answer,
                # [변경] 확인한 예약의 날짜·인원·금액으로 빠진 검색 조건을 채움. 답에 담긴 감정은 작성 담당이 이어서 반응
                "location": s.get("location") or b["area"], "check_in": s.get("check_in") or b["check_in_date"],
                "nights": s.get("nights") or b["nights"], "guests": s.get("guests") or b["guests"],
                "budget": s.get("budget") or int(b["paid"] / b["nights"])}

    async def confirm_cond(s):  # [변경] 6장 D interrupt: 앞 상담 조건을 그대로 쓸지 확인(바꿀 조건을 말하면 다시 분석)
        answer = interrupt({"question": lead(s.get("empathy")) + (
            f"앞 상담 조건 그대로 {s['location']} 기준, {s['check_in']}부터 {s['nights']}박, 인원 {s['guests']}명, "
            f"1박 {s['budget']}원 이하로 찾을까요? 바꿀 조건이 있으면 말씀해 주세요. (예: 응 / 4명이고 15만원 이하)")})
        r = await judge.ainvoke(answer)
        log.emit("cond_check", answer=answer, decision=r.decision, evidence=r.evidence)
        if r.decision == "동의":
            return {"cond_ok": True, "cond_changed": False}
        return {"cond_ok": True, "cond_changed": True, "message": s["message"] + "\n[추가 답변] " + answer}  # 새 조건으로 다시 분석

    async def ask_info(s):  # [변경] 6장 C 반복 + 6장 D interrupt: 빠진 조건만 묻고 분석으로 돌아감
        need = missing(s)
        answer = interrupt({"question": lead(s.get("empathy")) + "숙소를 찾으려면 알려 주세요: " + ", ".join(config.ASK[k] for k in need)})
        log.emit("ask_info", missing=need, answer=answer)
        return {"message": s["message"] + "\n[추가 답변] " + answer, "tries": s.get("tries", 0) + 1, "shown": s.get("empathy", "")}

    async def research(s):
        start = perf_counter()
        if s.get("booking_info"):  # [변경] 이미 확인한 예약은 넘겨서 시스템 담당을 다시 부르지 않게 함(필요한 워커만 호출)
            known = f"[이미 확인한 예약 · 다시 조회하지 말 것] 예약번호 {s['booking_id']} | {s['booking_info']}\n"
        else:
            known = f"[회원 예약번호] {s.get('booking_id') or '없음'}\n"
        facts = await investigate(known + s["message"])
        log.emit("research", seconds=round(perf_counter()-start, 3), facts=facts)
        return {"facts": facts}

    async def search(s):  # [변경] 정확한 후보 ID가 필요하므로 코드가 서버 도구를 직접 호출
        r = await call("search_accommodations", location=s["location"], check_in=s["check_in"],
                       nights=s["nights"], guests=s["guests"], budget=s["budget"], order=s.get("order") or "가까운 순")
        options = r.get("results", [])
        log.emit("search", count=len(options), ids=[o["stay_id"] for o in options], error=r.get("error"))
        return {"options": options}

    async def write(s):
        start = perf_counter()
        if s.get("options"):
            found = options_text(s["options"])
        elif s.get("rebook") and not missing(s):
            found = "조건에 맞는 숙소 없음. 숙소를 지어내지 말고 예산·위치·인원 변경 여부를 물어볼 것"
        else:
            found = f"검색하지 않음(대체 숙소 요청 없음 또는 빠진 조건: {', '.join(config.LABELS[k] for k in missing(s)) or '없음'})"  # [변경]
        # 사실과 감성 지침을 별도 구획으로 전달. 프롬프트 지시만으로 규정 준수가 보장되지는 않음.
        if s.get("follow"):  # [변경] 이어지는 질문: 공감·인사·환불 안내 반복 없이 바로 답
            flow = ("[이어지는 질문] 세 문장 이내로 짧게 바로 답한다. 앞에서 한 인사·공감·환불 안내 문장과 같은 문장 구조를 되풀이하지 않고, "
                    "출처는 꼭 필요할 때 문장 끝에 한 번만 쓴다. 사용자가 환불을 묻지 않았으면 환불은 언급하지 않는다.")
            if s.get("empathy"):  # 이번 말에 감정이 담겨 있으면 짧게 먼저 반응
                flow += " 이번 말에 담긴 감정에 짧은 공감 한 구절로 먼저 반응한다."
            if s.get("booked") and not s.get("options"):
                flow += f" [새 숙소 예약 완료: {s['booked']}] 숙소를 다시 추천하지 말고 질문에만 답한다."
        elif s.get("empathy"):  # [변경] 중립이고 확인 답에도 감정이 없으면 아래 공감 없는 지침으로
            flow = (f"앞에서 이미 한 공감: \"{s.get('shown', '')}\" → 같은 문장은 반복하지 말고, 사용자의 가장 최근 말([추가 답변] 포함)에 "
                    "드러난 마음에 먼저 한 문장으로 반응한 뒤 안내한다.")
        else:
            flow = "감정 표현이 없으므로 공감 문장 없이 바로 답한다."
        prompt = (f"[조사 근거: 규정·시스템 결과]\n{s.get('facts') or '(이어지는 질문이라 조사를 생략함)'}\n\n[숙소 후보: 서버 검색 결과, {s.get('order') or '가까운 순'}]\n{found}"
                  f"\n{s.get('note', '')}\n\n[응대 지침: 사실·자격을 바꾸는 근거가 아님]\n{s['style']}"
                  f"\n감정 추정={s['emotion']}, 강도={s.get('intensity')}, 불확실={s['uncertain']}, 근거 표현=\"{s.get('emotion_evidence', '')}\""
                  f"\n{flow}"
                  f"\n\n[사용자 원문]\n{s['message']}")
        reply = await writer(prompt)
        if s.get("booking_id") and not s.get("prev", {}).get("booking_id"):  # [변경] 첫 상담에서 한 번만. 환불은 판단하지 않고 앱 고객센터 담당자에게 연결(계획서: 환불 상담을 고객센터로 연결)
            stay_name = s.get("booking_info", "").split(" | ")[0]
            reply += ("\n\n[환불 상담] 환불 여부와 금액은 앱 고객센터 담당자가 판단해요(근거: NOL 고객센터 FAQ).\n"
                      f"예약번호 {s['booking_id']}{' (' + stay_name + ')' if stay_name else ''}로 {config.CONTACT}에 문의해 주세요. "
                      "(숙소 예약을 마치면 상담 요약 메일 전달도 도와드려요)")
        log.emit("write", seconds=round(perf_counter()-start, 3), style=s["style"], reply=reply)
        return {"reply": reply, "status": "answered"}

    async def choose(s):  # [변경] 사용자 숙소 선택
        answer = interrupt({"question": f"{s['reply']}\n\n{options_text(s['options'])}\n"
                                        "예약할 숙소 번호를 입력하세요. (예: 1 또는 1번 / 그만두려면 엔터)"})
        choice = ""
        for i, o in enumerate(s["options"], 1):  # [변경] "1", "1번", "1번으로" 모두 번호로 받음
            if answer.strip() in [str(i), f"{i}번", f"{i}번으로", f"{i} 번"]:
                choice = o["stay_id"]
        log.emit("choose", answer=answer, choice=choice)
        if not choice and answer.strip() and [c for c in answer.strip() if c not in "0123456789"] != []:  # [변경] 번호 대신 새 질문 → 다음 상담으로 이어 감
            return {"choice": "", "status": "next_question", "next_message": answer.strip(), "reply": ""}
        if not choice:
            return {"choice": "", "status": "not_selected", "reply": "숙소를 선택하지 않아 예약을 진행하지 않았습니다. " + config.RETRY_HINT}
        return {"choice": choice, "status": "selected"}

    async def confirm(s):  # [변경] 최종 조건 확인 → 자연어 답을 모델이 동의·거절·불명확으로 판단(기본값 승인 없음)
        q = await call("get_accommodation_details", stay_id=s["choice"], check_in=s["check_in"],
                       nights=s["nights"], guests=s["guests"])
        if "error" in q:
            return {"quote": q, "consent": False, "status": "unavailable", "reply": f"선택한 숙소를 예약할 수 없습니다: {q['error']}. " + config.RETRY_HINT}
        asks = s.get("asks", 0)
        ask = ("이 조건으로 가상 예약할까요? 편하게 답해 주세요. (예: 응, 좋아요 / 아니, 다른 데 볼래요)" if asks == 0
               else "예약을 진행할지 다시 한번 알려 주세요. (진행 / 그만두기)")
        answer = interrupt({"question": (lead(s.get("empathy")) if asks else "") + (
            f"[최종 예약 조건 · 가상 데이터]\n{q['name']} | {q['check_in_date']}부터 {q['nights']}박 | {q['guests']}명\n"
            f"총 {q['total_price']}원 | 입실 {q['check_in_time']} | {q['rule']} | 취소: {q['cancel']}\n{ask}")})
        r = await judge.ainvoke(answer)
        log.emit("consent", answer=answer, decision=r.decision, evidence=r.evidence, empathy=r.empathy)
        if r.decision == "불명확" and asks + 1 < config.MAX_CONFIRM:  # 애매하면 한 번 더 물음(6장 C 반복)
            return {"quote": q, "consent": False, "status": "unclear", "asks": asks + 1, "empathy": r.empathy}
        consent = r.decision == "동의"
        reason = "동의 여부를 확인하지 못해" if r.decision == "불명확" else "예약을 원하지 않으셔서"
        return {"quote": q, "consent": consent, "status": "" if consent else "booking_declined", "empathy": r.empathy,
                "reply": "" if consent else lead(r.empathy) + f"{reason} 예약을 만들지 않았습니다. " + config.RETRY_HINT}

    async def book(s):  # [변경] 동의 후 서버가 잔여 객실을 재확인하고 중복 예약을 막음
        r = await call("create_booking", stay_id=s["choice"], check_in=s["check_in"], nights=s["nights"],
                       guests=s["guests"], consent=s["consent"], request_id=f"{s['request_id']}-{s['choice']}")
        log.emit("booking", result=r)
        if r.get("booked"):  # 예약 사실은 코드로 정확히, 마지막 응원 한마디만 작성 담당이 씀
            minutes = next((o["minutes"] for o in s.get("options", []) if o["stay_id"] == s["choice"]), "?")
            cheer = await writer(f"[가상 예약 확정 정보]\n{r['name']} | {r['area']} | {s['location']}에서 {minutes}분 | "
                                 f"{r['check_in_date']} 입실(오늘은 {config.TODAY}) | {r['nights']}박\n\n{config.CHEER_RULE}")
            log.emit("cheer", reply=cheer)
            return {"booking": r, "booked": r["booking_id"], "status": "booked_mock", "reply": (
                f"가상 예약이 완료되었습니다(실제 예약·결제 아님). 예약번호 {r['booking_id']}\n"
                f"{r['name']} | {r['check_in_date']}부터 {r['nights']}박 {r['guests']}명 | 총 {r['total_price']}원 | 입실 {r['check_in_time']}\n"
                f"\n{cheer}")}
        return {"booking": r, "status": "sold_out", "retries": s.get("retries", 0) + 1,
                "note": f"[알림] 선택한 숙소는 방금 예약할 수 없게 됨({r.get('error', r.get('note'))}). 다시 검색한 후보임",
                "reply": "선택한 숙소가 예약 직전에 만실이 되어 예약하지 않았습니다."}

    async def refund_mail(s):  # [변경] 수업 send_email_tool + HITL: 동의하면 환불 상담 요약을 고객센터 담당자에게 메일로(가상)
        answer = interrupt({"question": s["reply"] + f"\n\n기존 예약({s['booking_id']}) 환불 상담 요약을 앱 고객센터 담당자에게 메일로 보내 드릴까요? (예: 응 / 아니)"})
        r = await judge.ainvoke(answer)
        log.emit("mail_consent", answer=answer, decision=r.decision, evidence=r.evidence)
        if r.decision != "동의":
            return {"reply": lead(r.empathy) + f"알겠어요. 환불 문의는 {config.CONTACT}로 직접 하실 수 있어요.", "mailed": False}
        body = (f"회원: {config.MEMBER}\n예약번호: {s['booking_id']}\n예약 정보: {s.get('booking_info', '')}\n"  # 본문은 코드가 작성(환불 약속 없음)
                f"상황: 입실 거절, 대체 숙소 가상 예약 {s['booked']}\n요청: 환불 가능 여부와 금액 확인 부탁드립니다.")
        sent = await call("send_email_tool", to=config.CS_EMAIL, subject=f"[환불 상담 요청] 예약번호 {s['booking_id']} 입실 거절", body=body)
        log.emit("mail", result=sent)
        return {"mailed": True, "reply": (f"고객센터 담당자({config.CS_EMAIL})에게 환불 상담 요약 메일을 보냈어요(가상 발송, 실제 메일 아님). "
                                          "환불 여부와 금액은 담당자가 확인해요.")}

    def after_analyze(s):
        if s["handoff"]:
            return "handoff"
        if s.get("other_member"):  # [변경] 다른 회원 예약 요청은 조회 없이 안내
            return "privacy"
        if s.get("follow") and s.get("refund_q") and not s["rebook"]:  # [변경] 이어지는 환불 질문은 짧은 고정 안내
            return "refund_info"
        if s["booking_id"] and not s.get("booking_ok"):  # [변경] 회원 예약에서 찾은 건은 먼저 확인
            return "check_booking"
        if s.get("follow") and s["rebook"] and s.get("carried") and s.get("new_search") and not s.get("cond_ok"):
            return "confirm_cond"  # [변경] 새 숙소 찾기에 앞 조건을 쓸 때는 먼저 확인
        if s["rebook"] and missing(s) and s.get("tries", 0) < config.MAX_ASK:
            return "ask_info"
        if s.get("follow") and s["rebook"] and not missing(s):  # [변경] 이어지는 숙소 질문은 조사 없이 바로 검색(필요한 워커만 호출)
            return "search"
        return "research"

    def after_check(s):  # [변경] 확인되면 원래 흐름, 아니면 종료
        return after_analyze(s) if s["booking_ok"] else END

    def after_confirm(s):  # [변경] 동의 → 예약, 불명확 → 다시 확인, 거절 → 종료
        if s["consent"]:
            return "book"
        return "confirm" if s["status"] == "unclear" else END

    def after_book(s):
        if s["status"] == "booked_mock":  # [변경] 거절된 예약이 있고 아직 메일을 안 보냈으면 환불 상담 메일 여부를 물음
            return "refund_mail" if s.get("booking_id") and not s.get("mailed") else END
        if config.MAX_RESEARCH < s.get("retries", 0):
            return END
        return "search"  # 만실 → 재검색 반복

    b = StateGraph(State)
    for name, fn in [("analyze", analyze), ("handoff", handoff), ("privacy", privacy), ("refund_info", refund_info), ("check_booking", check_booking), ("confirm_cond", confirm_cond), ("ask_info", ask_info), ("research", research),
                     ("search", search), ("write", write), ("choose", choose), ("confirm", confirm), ("book", book), ("refund_mail", refund_mail)]:
        b.add_node(name, fn)
    b.add_edge(START, "analyze")
    b.add_conditional_edges("analyze", after_analyze, ["handoff", "privacy", "refund_info", "check_booking", "confirm_cond", "ask_info", "research", "search"])
    b.add_conditional_edges("check_booking", after_check, ["handoff", "privacy", "refund_info", "confirm_cond", "ask_info", "research", "search", END])
    b.add_edge("handoff", END)
    b.add_edge("privacy", END)
    b.add_edge("refund_info", END)
    b.add_edge("ask_info", "analyze")
    b.add_conditional_edges("confirm_cond", lambda s: "analyze" if s["cond_changed"] else "search", ["analyze", "search"])
    b.add_conditional_edges("research", lambda s: "search" if s["rebook"] and not missing(s) else "write", ["search", "write"])
    b.add_edge("search", "write")
    b.add_conditional_edges("write", lambda s: "choose" if s.get("options") else END, ["choose", END])
    b.add_conditional_edges("choose", lambda s: "confirm" if s["choice"] else END, ["confirm", END])
    b.add_conditional_edges("confirm", after_confirm, ["book", "confirm", END])
    b.add_conditional_edges("book", after_book, ["search", "refund_mail", END])
    b.add_edge("refund_mail", END)
    return b.compile(checkpointer=InMemorySaver())  # 종료하면 소멸. 재개 시 중단 노드 처음부터 실행


def unpack(result):
    """MCP 도구 결과를 dict로 꺼냄(test_server.py와 같은 처리)."""
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        return json.loads(result)
    for block in result:
        if isinstance(block, dict) and block.get("type") == "text":
            return json.loads(block["text"])
    raise ValueError(f"도구 결과 형식 확인 필요: {type(result).__name__}")


@asynccontextmanager
async def create_runtime(log):
    load_dotenv(config.ROOT / ".env")
    model = ChatGoogleGenerativeAI(model=config.MODEL, temperature=0.0)
    Analysis = create_model(
        "Analysis",
        emotion=(Literal[tuple(config.EMOTIONS)], Field(description="텍스트에 나타난 감정의 작업용 분류. 중립은 명확한 감정 표현이 관찰되지 않음. " + config.EMOTION_CUES)),
        uncertain=(bool, Field(description="문맥이 부족하거나 단서가 상충해 감정 추정이 불확실하면 true. 중립과 별개")),
        intensity=(int, Field(description="감정 강도 1~5. 1=약함, 5=매우 강함. '정말·너무'·욕설·반복된 문장부호가 많을수록 높게. 중립이면 1")),  # [변경] 6장
        evidence=(str, Field(description="원문에서 짧게 인용한 감정 표현이나 반복된 문장부호(!!!, ....). 명확한 단서가 없으면 빈 문자열")),
        handoff=(bool, Field(description=config.HANDOFF_RULE + ". 감정 라벨과 별개로 판단")),
        refund_q=(bool, Field(description="환불을 해 달라거나 왜 안 되는지·언제 되는지 등 환불을 묻는 말이면 true")),
        ask_stay=(bool, Field(description="숙소 추천·검색·가격·남은 방·예약을 직접 묻거나 요청하면 true. 환불·규정·다른 질문이면 false")),
        other_member=(bool, Field(description="친구·가족·다른 회원 아이디 등 다른 사람의 예약 내역을 조회·확인해 달라는 요청이면 true. 친구와 함께 묵을 숙소를 찾아 달라는 것은 false")),
        no_stay=(bool, Field(description="오늘 묵을 곳이 필요 없다고 분명히 말하면(집에 간다, 숙소는 해결됐다, 숙소는 필요 없다) true. 그 밖에는 모두 false")),  # [변경] 이하
        booking_id=(str, Field(description="원문의 기존 예약번호(B로 시작). 없으면 빈 문자열")),
        location=(str, Field(description=f"현재 위치. {config.PLACES} 중 하나로만 쓰고 없으면 빈 문자열")),
        check_in=(str, Field(description="입실 날짜 YYYY-MM-DD. '오늘'은 오늘 날짜, '내일'은 오늘 다음 날. 없으면 빈 문자열")),
        nights=(int, Field(description="숙박 일수. 없으면 0")),
        guests=(int, Field(description="인원 수. 없으면 0")),
        budget=(int, Field(description="1박 최대 예산(원). '10만원'은 100000. 없으면 0")),
        order=(Literal["가까운 순", "싼 순"], Field(description="'제일 싼 곳·저렴한 곳'을 물으면 싼 순, 그 밖에는 가까운 순")),
        empathy=(str, Field(description=config.EMPATHY_LINE)),  # [변경] 답할 때마다 감정에 먼저 반응
    )
    structured = model.with_structured_output(Analysis)
    Consent = create_model(  # [변경] 예약 동의 판단 양식(Analysis와 같은 구조화 출력)
        "Consent",
        decision=(Literal["동의", "거절", "불명확"], Field(description=config.CONSENT_RULE)),
        evidence=(str, Field(description="판단 근거가 된 사용자 표현. 빈 답이면 빈 문자열")),
        empathy=(str, Field(description=config.EMPATHY_LINE)),  # [변경] 확인 답에 섞인 감정에도 반응
    )
    judge = RunnableLambda(lambda answer: "[예약 확인 질문에 대한 사용자 답]\n" + (answer or "(빈 답)")) | model.with_structured_output(Consent)
    analyzer = RunnableLambda(lambda message: f"오늘 날짜: {config.TODAY}\n표현된 감정, 이관 조건, 숙소 검색 조건을 구분해 분석하세요. "
                              "원문에 없는 조건은 지어내지 말고 비워 두세요.\n\n" + message) | structured
    async with MCPAdapter(config.ROOT / "mcp_server.py") as adapter:
        tools = {t.name: t for t in await adapter.list_tools()}
        # 조사 담당에게는 조회 도구만 제공. 검색·예약 도구는 그래프 노드가 정해진 단계에서만 호출.
        system_tools = [tools[n] for n in ("get_booking", "get_accommodation_details") if n in tools]  # [변경]
        if not system_tools:
            raise ValueError("허용한 MCP 조회 도구가 없음. 서버 도구명과 허용 목록을 맞추세요.")
        log.emit("mcp_connected", tools=list(tools), system_agent_tools=[t.name for t in system_tools])
        policy_agent = create_agent(model, tools=[search_policy], system_prompt=f"당신은 {config.POLICY_ROLE}입니다. 반드시 문서를 검색해 조항·출처를 세 줄 이내로 보고하세요. 조항에 '예시', '숙소마다 다름', '확인해야 한다' 같은 조건이 있으면 빼지 말고 함께 보고하세요. 관련 근거가 없으면 없다고 쓰세요. 사용자 안내문은 쓰지 마세요.")
        system_agent = create_agent(model, tools=system_tools, system_prompt=f"당신은 {config.SYSTEM_ROLE}입니다. B로 시작하는 값은 예약번호이므로 get_booking으로, S로 시작하는 값은 숙소 ID이므로 get_accommodation_details로 조회하세요. 도구로 조회한 값만 보고하세요. ID를 지어내지 말고 없으면 추가 정보가 필요하다고 쓰세요. 예약을 만들거나 약속하지 마세요.")

        async def ask(agent, message):
            result = await agent.ainvoke({"messages": [{"role": "user", "content": message}]},
                                       config={"callbacks": [log], "recursion_limit": config.AGENT_LIMIT})
            return result["messages"][-1].text

        @tool
        async def ask_policy_agent(request: str) -> str:
            """문서 담당에게 규정 근거를 물어본다."""
            return await ask(policy_agent, request)

        @tool
        async def ask_system_agent(request: str) -> str:
            """시스템 담당에게 예약·숙소 상태를 물어본다. 원문 ID를 함께 넘긴다."""
            return await ask(system_agent, request)

        ask_policy_agent.description = config.POLICY_WHEN
        ask_system_agent.description = config.SYSTEM_WHEN + ". 원문의 ID를 함께 전달한다."
        supervisor = create_agent(model, tools=[ask_policy_agent, ask_system_agent],
                                  system_prompt=f"당신은 {config.SERVICE} 조사 감독입니다. 필요한 담당에게만 물어보세요. 환불 문의 절차·규정은 문서 담당, 기존 예약 상태는 시스템 담당에게 원문의 예약번호(B로 시작)를 넘겨 확인하고 각각 출처·조회값을 보존해 보고하세요. [이미 확인한 예약]이 주어지면 시스템 담당을 다시 부르지 말고 그 정보를 그대로 보고하세요. 대체 숙소 후보 검색은 다음 단계에서 하므로 하지 마세요. 답장을 작성하거나 접수·환불을 약속하지 마세요.")
        writer_agent = create_agent(model, tools=[], system_prompt=f"당신은 {config.SERVICE} 답변 담당입니다. 관찰된 표현에만 근거해 응대 지침을 적용하고 사실·규정 조건은 바꾸지 마세요.\n" + "\n".join(config.WRITER_RULES))

        async def investigate(message):
            return await ask(supervisor, message)

        async def writer(prompt):
            return await ask(writer_agent, prompt)

        async def call(name, **args):  # [변경] 그래프 노드가 MCP 도구를 직접 호출(이벤트 로그 유지)
            return unpack(await tools[name].ainvoke(args, config={"callbacks": [log]}))

        yield build_graph(analyzer, investigate, writer, judge, call, log)


async def consult(graph, log, message, prev, case_id=None):
    """상담 한 건: 사용자의 첫 문장부터 예약·안내가 끝날 때까지. 중간 질문은 interrupt로 이어서 받음."""
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6]
    log.emit("start", mode="real_api", run_id=run_id, case=case_id, model=config.MODEL, message=message)
    start = perf_counter()
    cfg = {"configurable": {"thread_id": run_id}, "recursion_limit": config.GRAPH_LIMIT}
    out = await graph.ainvoke({"message": message, "prev": prev, "tries": 0, "retries": 0, "request_id": run_id}, cfg)
    while "__interrupt__" in out:  # [변경] 6장 D interrupt + project_1 input(): 사람이 직접 답함
        print("\n" + out["__interrupt__"][0].value["question"])
        answer = input("나: ").strip()
        log.emit("user_answer", answer=answer)
        out = await graph.ainvoke(Command(resume=answer), cfg)
    if out.get("reply"):
        print("\n" + out["reply"])
    log.emit("finish", status=out.get("status"), reply=out.get("reply"), seconds=round(perf_counter()-start, 3))
    return out


async def run(args):
    session_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%S") + "_" + uuid4().hex[:6]
    output = config.ROOT / "results"
    output.mkdir(exist_ok=True)
    log = Log(output / f"{session_id}.jsonl")
    async with create_runtime(log) as graph:
        if args.case or args.message:  # 예문·지정 문장: 상담 한 건만 실행(테스트·재현용)
            await consult(graph, log, args.message if args.message else config.CASES[args.case], {}, args.case)
            return
        # [변경] project_1 02_chat.py 방식: 한 번 실행하고 exit 전까지 대화를 이어 감. 감정은 에이전트가 문장에서 판단
        print(f"\n{config.SERVICE}입니다. 가상 회원 {config.MEMBER}님으로 연결되었습니다(본인 예약만 조회).")
        print("지금 상황을 편하게 말씀해 주세요. 종료: exit\n")
        prev, message = {}, ""
        while True:
            if not message:
                try:
                    message = input("나: ").strip()
                except (KeyboardInterrupt, EOFError):
                    break
            if message.lower() in ("exit", "quit"):
                break
            if not message:
                continue
            out = await consult(graph, log, message, prev)
            prev = {k: out.get(k) for k in CONDITIONS + ["booking_id", "booking_ok", "booking_info", "booked", "mailed"]}  # [변경] 다음 질문에 이어 씀
            message = out.get("next_message", "")
            if not message:
                print("\n다른 도움이 필요하시면 말씀해 주세요. 종료: exit\n")

if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--case", choices=list(config.CASES), help="미리 준비한 예문으로 상담 한 건 실행(테스트용). 없으면 대화 모드")
    parser.add_argument("--message", help="문장을 지정해 상담 한 건 실행(테스트용)")
    asyncio.run(run(parser.parse_args()))
