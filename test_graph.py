"""[변경] 실제 LangGraph + 정해진 모의 응답 시험. API·RAG·모델 품질 검증이 아님."""
import asyncio
from types import SimpleNamespace
from langchain_core.runnables import RunnableLambda
from langgraph.types import Command
from project import build_graph, Log
import config

FULL = dict(location="경포해변", check_in="2026-12-19", nights=1, guests=2, budget=100000)
OPTION = {"stay_id": "S03", "name": "모의 펜션", "minutes": 6, "total_price": 99000, "nights": 1,
          "check_in_time": "16:00", "rule": "모의", "cancel": "모의"}
QUOTE = {**OPTION, "check_in_date": "2026-12-19", "guests": 2, "area": "경포해변"}


def make(emotion="중립", uncertain=False, intensity=3, evidence="모의 단서", handoff=False, rebook=True, cond=FULL, results=(OPTION,), book_results=None, booking_id="B2001", order="가까운 순", empathy="", other_member=False, ask_stay=False, refund_q=False):
    """모의 분석·조사·작성·서버. 서버 호출과 작성 프롬프트를 기록해 검사함."""
    calls, prompts, booked = [], [], []
    book_results = list(book_results or [{"booked": True, "booking_id": "VB-0001", **QUOTE}])

    def analyze(message):
        values = FULL if "1박 2명" in message else cond  # 추가 답변에 조건이 들어오면 모두 채워짐
        return SimpleNamespace(emotion=emotion, uncertain=uncertain, evidence=evidence, intensity=intensity, handoff=handoff,
                               no_stay=not rebook, ask_stay=ask_stay, refund_q=refund_q, other_member=other_member, booking_id=booking_id,  # 빠진 조건은 실제 모델처럼 빈 값("" 또는 0)
                               location=values.get("location", ""), check_in=values.get("check_in", ""),
                               nights=values.get("nights", 0), guests=values.get("guests", 0), budget=values.get("budget", 0), order=order, empathy=empathy)

    async def investigate(message):
        calls.append(("investigate", {"message": message}))
        if handoff:
            raise AssertionError("이관 경로에서 조사는 실행되면 안 됨")
        return "[모의 문서] 1.1 고객센터 경로"

    async def writer(prompt):
        prompts.append(prompt)
        return "모의 답변. 실제 모델 결과 아님."

    async def call(name, **args):
        calls.append((name, args))
        if name == "list_bookings":
            return {"bookings": [{"booking_id": "B1987", "status": "이용 완료"}, {"booking_id": "B2001", "status": "입실 거절(모의)"}]}
        if name == "get_booking":
            return {"booking_id": "B2001", "stay_name": "모의 펜션", "area": "경포해변", "check_in_date": "2026-12-19",
                    "nights": 1, "guests": 2, "paid": 120000, "status": "입실 거절(모의)"}
        if name == "search_accommodations":
            return {"results": list(results)}
        if name == "get_accommodation_details":
            return QUOTE
        if name == "send_email_tool":
            return {"sent": True, "to": args["to"]}
        result = book_results[len(booked)]  # 예약 시도 순서대로 정해 둔 결과
        booked.append(result)
        return result

    def judge(answer):  # 모의 동의 판단. 실제로는 모델이 자연어 답을 분류함
        decision = {"예": "동의", "응": "동의", "ㅇㅋ": "동의", "아니요": "거절", "별로": "거절"}.get(answer.strip(), "불명확")
        return SimpleNamespace(decision=decision, evidence=answer, empathy="마음이 복잡하셨겠어요." if "별로" in answer else "")

    graph = build_graph(RunnableLambda(analyze), investigate, writer, RunnableLambda(judge), call, Log())
    return graph, calls, prompts


async def play(graph, answers, thread):
    """run()의 input 루프와 같은 방식으로 interrupt에 답을 넣음."""
    cfg = {"configurable": {"thread_id": thread}, "recursion_limit": config.GRAPH_LIMIT}
    out = await graph.ainvoke({"message": "모의 요청", "tries": 0, "retries": 0, "request_id": thread}, cfg)
    questions = []
    i = 0
    while "__interrupt__" in out:
        questions.append(out["__interrupt__"][0].value["question"])
        answer = answers[i] if i < len(answers) else ""  # 정해 둔 답을 차례로, 없으면 빈 답
        i += 1
        out = await graph.ainvoke(Command(resume=answer), cfg)
    return out, questions


def names(calls):
    return [n for n, _ in calls]


async def main():
    passed = 0
    # 1. 감정만 바꿔도 검색 인자·후보는 같고 응대 지침만 달라짐 → 선택·동의 후 가상 예약
    searched = []
    for emotion, uncertain in [("중립", False), ("분노", False), ("불안", False), ("슬픔", True)]:
        graph, calls, prompts = make(emotion, uncertain)
        out, qs = await play(graph, ["1", "예"], f"emo-{emotion}")
        style = config.UNCERTAIN_STYLE if uncertain else config.STYLE_RULES[emotion]
        assert out["style"][:len(style)] == style and out["style"] in prompts[0]
        assert ("[가상 예약 확정 정보]" in prompts[-1]) and "모의 답변. 실제 모델 결과 아님.\n\n기존 예약" in qs[-1]  # 예약 후에만 응원 한마디(메일 질문 위에 표시)
        assert out["status"] == "booked_mock" and len([n for n in names(calls) if n == "create_booking"]) == 1
        searched.append([a for n, a in calls if n == "search_accommodations"])
        passed += 1
    assert [s for s in searched if s != searched[0]] == []  # 감정이 검색 조건을 바꾸지 않음
    # 1-1. 강도·문장부호 단서에 따른 응대 무게(사실·검색은 그대로)
    graph, calls, prompts = make("분노", intensity=5, evidence="!!!")
    out, _ = await play(graph, [""], "strong-mark")
    assert config.INTENSITY_RULES["강함"] in out["style"] and config.MARK_ONLY_RULE in out["style"]
    assert not any("[가상 예약 확정 정보]" in p for p in prompts)  # 예약하지 않으면 응원 문장 없음
    graph, _, _ = make("불안", intensity=1, evidence="걱정돼요")
    out, _ = await play(graph, [""], "weak-word")
    assert config.INTENSITY_RULES["약함"] in out["style"] and config.MARK_ONLY_RULE not in out["style"]
    graph, _, _ = make("중립", intensity=1, evidence="")
    out, _ = await play(graph, [""], "neutral-style")
    assert out["style"] == config.STYLE_RULES["중립"]  # 중립은 공감·강도 지침 없음
    passed += 3
    # 2. 조건 누락 → 위치는 기존 예약에서 채우고 빠진 것만 질문 → 다시 분석
    graph, calls, _ = make(cond={})
    out, questions = await play(graph, ["오늘 1박 2명 10만원", "1", "예"], "missing")
    assert "get_booking" in names(calls) and "지금 계신 곳" not in questions[0] and "인원" in questions[0]
    assert out["status"] == "booked_mock"
    passed += 1
    # 3. 계속 답하지 않으면 질문 한도 후 검색 없이 안내만 함
    graph, calls, _ = make(cond={})
    out, questions = await play(graph, [], "no-answer")
    assert len(questions) == config.MAX_ASK and "search_accommodations" not in names(calls)
    passed += 1
    # 4. 조건에 맞는 숙소 없음 → 선택 단계 없이 종료(숙소를 지어내지 않음)
    graph, calls, prompts = make(results=())
    out, questions = await play(graph, [], "none")
    assert questions == [] and out["status"] == "answered" and "숙소 없음" in prompts[0]
    passed += 1
    # 5. 예약 동의 거절·무응답 → create_booking 호출 없음
    for answer in ["아니요", ""]:
        graph, calls, _ = make()
        out, _ = await play(graph, ["1", answer], f"decline-{answer}")
        assert out["status"] == "booking_declined" and "create_booking" not in names(calls)
        passed += 1
    # 5-1. 자연어 동의('응'·'ㅇㅋ') → 예약, '별로' → 예약 안 함
    for answer, expected in [("응", "booked_mock"), ("ㅇㅋ", "booked_mock"), ("별로", "booking_declined")]:
        graph, calls, _ = make()
        out, questions = await play(graph, ["1", answer], f"natural-{answer}")
        assert out["status"] == expected and (("create_booking" in names(calls)) == (expected == "booked_mock"))
        passed += 1
    # 5-2. 불명확 → 한 번 더 확인 → '응'이면 예약 / 두 번 모두 불명확이면 예약 안 함
    graph, calls, _ = make()
    out, questions = await play(graph, ["1", "음..", "응"], "unclear-then-yes")
    assert out["status"] == "booked_mock" and len(questions) == 4 and "다시 한번" in questions[2]
    graph, calls, _ = make()
    out, questions = await play(graph, ["1", "음..", "글쎄"], "unclear-twice")
    assert out["status"] == "booking_declined" and "create_booking" not in names(calls) and "확인하지 못해" in out["reply"]
    passed += 2
    # 6. 숙소 번호를 고르지 않으면 예약 단계로 가지 않음
    graph, calls, _ = make()
    out, _ = await play(graph, ["9"], "not-selected")
    assert out["status"] == "not_selected" and "get_accommodation_details" not in names(calls)
    passed += 1
    # 7. 동의 후 만실 → 예약 중단, 다시 검색 → 재선택·동의 후 예약
    graph, calls, prompts = make(book_results=[{"booked": False, "error": "만실"},
                                               {"booked": True, "booking_id": "VB-0002", **QUOTE}])
    out, _ = await play(graph, ["1", "예", "1", "예"], "sold-out")
    assert len([n for n in names(calls) if n == "search_accommodations"]) == 2 and out["status"] == "booked_mock"
    assert "방금 예약할 수 없게 됨" in prompts[1]
    passed += 1
    # 8. 같은 실행에서 예약 요청 ID가 고정되어 서버의 중복 방지에 쓰임
    rid = [a["request_id"] for n, a in calls if n == "create_booking"]
    assert rid[0] == rid[1] == "sold-out-S03"
    passed += 1
    # 9. 이관 → 조사·검색·예약 없이 상담 요약만
    graph, calls, prompts = make(handoff=True)
    out, _ = await play(graph, [], "handoff")
    assert out["status"] == "handoff" and calls == [] and prompts == [] and "접수되지 않았습니다" in out["reply"]
    passed += 1
    # 11. 예약번호·조건 없이 하소연 → 회원 예약에서 B2001을 찾아 "이 예약이 맞나요?" 확인 → 맞다면 그 예약의 위치·날짜·인원·금액으로 검색
    graph, calls, prompts = make(booking_id="", cond={}, empathy="모의 공감 문장.")  # 중립인데 모델이 공감 문장을 만들어도 붙이지 않음
    out, questions = await play(graph, ["응", "1", "예"], "member")
    assert ("list_bookings", {"customer_id": config.MEMBER}) in calls and "이 예약이 맞나요" in questions[0]
    assert "모의 공감 문장" not in questions[0] and "공감 문장 없이" in prompts[0]  # 확인 답 "응"에도 감정이 없으면 작성도 공감 없이
    s = [a for n, a in calls if n == "search_accommodations"][0]
    assert (s["location"], s["check_in"], s["nights"], s["guests"], s["budget"]) == ("경포해변", "2026-12-19", 1, 2, 120000)
    assert out["status"] == "booked_mock"
    passed += 1
    # 11-1. 하소연이 섞인 확인 답(불명확 판단)도 숙소 추천까지 진행. 예약은 하지 않음(마지막 동의 단계에서 다시 확인)
    graph, calls, _ = make(booking_id="", cond={})
    out, questions = await play(graph, ["오 맞아... 나 어떡해 ㅠㅠ 집도 멀어 ㅠㅠ"], "vent")
    assert "search_accommodations" in names(calls) and "create_booking" not in names(calls) and len(questions) == 2
    passed += 1
    # 11-2. 답할 때마다 감정에 먼저 반응: 첫 문장 공감 → 예약 확인 질문 앞, 확인 답의 공감 → 작성 담당에게 전달
    graph, calls, prompts = make(emotion="불안", booking_id="", cond={}, empathy="숙소 앞에서 거절당하셔서 많이 당황스러우셨겠어요.")
    out, questions = await play(graph, ["오 맞아... 나 어떡해 ㅠㅠ 집도 멀어 ㅠㅠ"], "empathy")
    assert questions[0][:len("숙소 앞에서")] == "숙소 앞에서" and "이 예약이 맞나요" in questions[0]
    assert "이미 한 공감: \"숙소 앞에서" in prompts[0] and "[추가 답변] 오 맞아" in prompts[0]  # 확인 답의 하소연은 작성 담당이 이어서 반응
    passed += 1
    # 11-3. 예약을 거절하면 그 답의 감정에 먼저 반응한 뒤 안내
    graph, calls, _ = make()
    out, _ = await play(graph, ["1", "별로"], "decline-empathy")
    assert out["reply"][:len("마음이 복잡하셨겠어요.")] == "마음이 복잡하셨겠어요." and "create_booking" not in names(calls)
    passed += 1
    # 11-4. 환불은 앱 고객센터 담당자에게 연결: 숙소 추천 답 뒤에 상담 요약(예약번호)과 연락 경로가 붙음
    graph, calls, _ = make()
    out, questions = await play(graph, [], "refund-link")
    assert "[환불 상담] 환불 여부와 금액은 앱 고객센터 담당자가 판단해요" in questions[0]
    assert "예약번호 B2001로 NOL 고객센터" in questions[0] and "1) 모의 펜션" in questions[0]
    passed += 1
    # 11-5. 예약을 확인했으면 조사 감독에게 확인한 예약 정보를 넘김(시스템 담당 재조회 방지) + 요약에 숙소 이름
    graph, calls, _ = make(booking_id="", cond={})
    out, questions = await play(graph, ["응 맞아"], "known")
    sent = [a["message"] for n, a in calls if n == "investigate"][0]
    assert "[이미 확인한 예약 · 다시 조회하지 말 것] 예약번호 B2001 | 모의 펜션 | 경포해변" in sent
    assert "예약번호 B2001 (모의 펜션)로" in questions[1]
    passed += 1
    # 11-6. 다른 회원(친구) 예약 요청 → 조회·검색 없이 개인정보 보호 안내
    graph, calls, _ = make(other_member=True)
    out, questions = await play(graph, [], "friend")
    assert out["status"] == "other_member" and "본인 예약만" in out["reply"] and calls == [] and questions == []
    passed += 1
    # 11-7. 이어지는 숙소 질문(앞 상담 있음) → 조사 생략하고 바로 검색, 작성 담당에게 반복 금지 지시, 환불 연결 문구 반복 없음
    graph, calls, prompts = make(order="싼 순")
    cfg = {"configurable": {"thread_id": "follow"}, "recursion_limit": config.GRAPH_LIMIT}
    prev = {"booking_id": "B2001", "booking_ok": True, "booking_info": "모의 펜션 | 경포해변"}
    out = await graph.ainvoke({"message": "제일 싼 곳은?", "prev": prev, "tries": 0, "retries": 0, "request_id": "follow"}, cfg)
    q = out["__interrupt__"][0].value["question"]
    assert "investigate" not in names(calls) and "search_accommodations" in names(calls)
    assert "[이어지는 질문]" in prompts[0] and "[환불 상담]" not in q
    passed += 1
    # 11-8. 새 숙소 예약을 마친 뒤 환불 질문 → 숙소를 다시 추천하지 않음 / 숙소를 직접 물으면 검색
    prev = {"booking_id": "B2001", "booking_ok": True, "booking_info": "모의 펜션 | 경포해변", "booked": "VB-0001",
            "location": "경포해변", "check_in": "2026-12-19", "nights": 1, "guests": 2, "budget": 120000}
    graph, calls, prompts = make(cond={}, ask_stay=False)
    out = await graph.ainvoke({"message": "환불은 왜 너가 못해줘?", "prev": prev, "tries": 0, "retries": 0, "request_id": "after"},
                              {"configurable": {"thread_id": "after"}, "recursion_limit": config.GRAPH_LIMIT})
    assert "search_accommodations" not in names(calls) and "__interrupt__" not in out and "[새 숙소 예약 완료: VB-0001]" in prompts[0]
    graph, calls, _ = make(cond={}, ask_stay=True)
    cfg2 = {"configurable": {"thread_id": "after2"}, "recursion_limit": config.GRAPH_LIMIT}
    out = await graph.ainvoke({"message": "다른 숙소도 보여줘", "prev": prev, "tries": 0, "retries": 0, "request_id": "after2"}, cfg2)
    assert "앞 상담 조건 그대로" in out["__interrupt__"][0].value["question"]  # 예약 후 새로 찾을 때는 조건 확인부터
    await graph.ainvoke(Command(resume="응"), cfg2)
    assert "search_accommodations" in names(calls)
    passed += 1
    # 11-9. 숙소 번호는 "1번"으로 답해도 선택됨
    graph, calls, _ = make()
    out, _ = await play(graph, ["1번", "응"], "beon")
    assert out["status"] == "booked_mock"
    passed += 1
    # 11-10. 예약 후 환불 상담 요약 메일: 동의하면 고객센터 담당자에게 가상 발송(본문은 코드가 작성), 아니면 보내지 않음
    graph, calls, _ = make()
    out, questions = await play(graph, ["1", "응", "응"], "mail-yes")
    mail = [a for n, a in calls if n == "send_email_tool"]
    assert len(mail) == 1 and mail[0]["to"] == config.CS_EMAIL and "예약번호: B2001" in mail[0]["body"] and "VB-0001" in mail[0]["body"]
    assert "메일로 보내 드릴까요" in questions[-1] and "가상 예약이 완료" in questions[-1] and out["mailed"] and "가상 발송" in out["reply"]
    graph, calls, _ = make()
    out, _ = await play(graph, ["1", "응", "아니요"], "mail-no")
    assert "send_email_tool" not in names(calls) and out["status"] == "booked_mock" and not out["mailed"]
    passed += 1
    # 11-11. 이어지는 환불 질문(메일 보낸 뒤) → 조사·검색·작성 없이 공감 + 정해진 두 문장
    prev = {"booking_id": "B2001", "booking_ok": True, "booked": "VB-0001", "mailed": True, "location": "경포해변",
            "check_in": "2026-12-19", "nights": 1, "guests": 2, "budget": 120000}
    graph, calls, prompts = make(emotion="분노", cond={}, refund_q=True, empathy="답답하셨겠어요.")
    out = await graph.ainvoke({"message": "너가 환불 왜 못해줘?", "prev": prev, "tries": 0, "retries": 0, "request_id": "rq"},
                              {"configurable": {"thread_id": "rq"}, "recursion_limit": config.GRAPH_LIMIT})
    assert out["status"] == "refund_info" and calls == [] and prompts == [] and "이미 담당자에게 메일로" in out["reply"]
    assert out["reply"][:len("답답하셨겠어요.")] == "답답하셨겠어요." and len(out["reply"].split("\n")) == 3
    passed += 1
    # 11-12. 예약 후 "내일 묵을 곳 찾아줘" → 앞 조건(2명·12만원·경포해변)을 그대로 쓸지 먼저 확인
    prev = {"booking_id": "B2001", "booking_ok": True, "booked": "VB-0001", "mailed": True, "location": "경포해변",
            "check_in": "2026-12-19", "nights": 1, "guests": 2, "budget": 120000}
    graph, calls, _ = make(cond={"check_in": "2026-12-20"}, ask_stay=True)
    cfg = {"configurable": {"thread_id": "cond-yes"}, "recursion_limit": config.GRAPH_LIMIT}
    out = await graph.ainvoke({"message": "내일 묵을 곳 예약해줘", "prev": prev, "tries": 0, "retries": 0, "request_id": "cy"}, cfg)
    q = out["__interrupt__"][0].value["question"]
    assert "앞 상담 조건 그대로" in q and "인원 2명" in q and "1박 120000원 이하" in q and "2026-12-20" in q
    out = await graph.ainvoke(Command(resume="응"), cfg)
    s1 = [a for n, a in calls if n == "search_accommodations"][0]
    assert (s1["check_in"], s1["guests"], s1["budget"]) == ("2026-12-20", 2, 120000)
    graph, calls, _ = make(cond={"check_in": "2026-12-20"}, ask_stay=True)
    cfg = {"configurable": {"thread_id": "cond-new"}, "recursion_limit": config.GRAPH_LIMIT}
    await graph.ainvoke({"message": "내일 묵을 곳 예약해줘", "prev": prev, "tries": 0, "retries": 0, "request_id": "cn"}, cfg)
    out = await graph.ainvoke(Command(resume="나랑 친구들 4명이서 15만원 이하로"), cfg)
    assert "[추가 답변] 나랑 친구들 4명이서" in out["message"] and "search_accommodations" in names(calls)  # 다시 분석 후 검색(확인은 한 번만)
    # 같은 날짜 목록을 다시 정렬하는 질문("제일 싼 곳은?")은 확인 없이 바로 검색
    passed += 1
    # 12. 예약 확인에 아니라고 하면 검색·예약 없이 종료
    graph, calls, _ = make(booking_id="", cond={})
    out, _ = await play(graph, ["아니요"], "not-mine")
    assert out["status"] == "booking_unconfirmed" and "search_accommodations" not in names(calls)
    passed += 1
    # 13. 숙소 번호 대신 새 질문 → 예약하지 않고 다음 상담으로 넘김 / 싼 순 요청은 서버 검색에 전달
    graph, calls, _ = make(order="싼 순")
    out, _ = await play(graph, ["제일 싼 곳은 어디야?"], "next")
    assert out["status"] == "next_question" and out["next_message"] == "제일 싼 곳은 어디야?" and "create_booking" not in names(calls)
    assert [a for n, a in calls if n == "search_accommodations"][0]["order"] == "싼 순"
    passed += 1
    # 10. 환불 문의만 있으면 숙소 검색 없이 안내(환불 결과를 기다리는 구조 아님)
    graph, calls, _ = make(rebook=False, cond={})
    out, questions = await play(graph, [], "refund-only")
    assert questions == [] and "search_accommodations" not in names(calls) and out["status"] == "answered"
    passed += 1
    print(f"PASS {passed}건: 감정별 응대·조건 질문·결과 없음·자연어 동의/거절/불명확·미선택·만실 재검색·중복 방지 ID·이관·환불만·회원 예약 확인·이어지는 질문·싼 순. 실제 API 검증 아님.")


if __name__ == "__main__":
    asyncio.run(main())
