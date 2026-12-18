"""[변경] 실제 별도 MCP 서버에 연결해 숙소 도구를 시험. 모델·키·임베딩은 사용하지 않음."""
import asyncio
import json
from pathlib import Path
from langchain.mcp import MCPAdapter
import config


def unpack(result):
    if isinstance(result, dict):
        return result
    if isinstance(result, str):
        return json.loads(result)
    for block in result:
        if isinstance(block, dict) and block.get("type") == "text":
            return json.loads(block["text"])
    raise ValueError(f"도구 결과 형식 확인 필요: {type(result).__name__}")


async def main():
    async with MCPAdapter(Path(__file__).parent / "mcp_server.py") as adapter:
        tools = {t.name: t for t in await adapter.list_tools()}
        call = lambda name, **a: tools[name].ainvoke(a)
        assert set(tools) == {"get_booking", "list_bookings", "search_accommodations", "get_accommodation_details", "create_booking", "send_email_tool"}
        sent = unpack(await call("send_email_tool", to=config.CS_EMAIL, subject="[시험]", body="가상"))  # 가상 발송만
        assert sent["sent"] is True and sent["to"] == config.CS_EMAIL
        # 로그인 회원(person1) 예약 목록(수업 list_orders). 다른 회원(person2) 목록·예약은 볼 수 없음
        assert unpack(await call("list_bookings", customer_id="person2"))["bookings"] == []
        mine = unpack(await call("list_bookings", customer_id="person1"))["bookings"]
        assert [b["booking_id"] for b in mine] == ["B1987", "B2001"] and "입실 거절" in mine[1]["status"]
        # 기존 예약 조회·다른 고객 예약 거절
        assert unpack(await call("get_booking", booking_id="b2001"))["area"] == "경포해변"
        assert "error" in unpack(await call("get_booking", booking_id="B2002"))
        assert "error" in unpack(await call("get_booking", booking_id="B9999"))
        # 검색: 가까운 순 정렬, 예산 초과·만실·인원 초과 제외
        cond = dict(location="경포해변", check_in="2026-12-19", nights=1, guests=2, budget=100000)
        found = unpack(await call("search_accommodations", **cond))
        ids = [r["stay_id"] for r in found["results"]]
        assert ids == ["S03", "S01", "S04", "S06"], ids
        assert "S05" not in ids  # 만실
        assert [r["minutes"] for r in found["results"]] == [6, 15, 20, 22]  # 가까운 순
        cheap = unpack(await call("search_accommodations", **cond, order="싼 순"))["results"]  # 싼 순
        assert [r["stay_id"] for r in cheap] == ["S01", "S06", "S04", "S03"]  # 55,000 → 65,000 → 89,000 → 99,000
        # 조건에 맞는 숙소 없음 → 빈 목록(지어내지 않음), 기준 장소 아님 → 오류
        none = unpack(await call("search_accommodations", **{**cond, "location": "주문진항", "guests": 6, "budget": 50000}))
        assert none["results"] == []
        assert "error" in unpack(await call("search_accommodations", **{**cond, "location": "서울역"}))
        # 상세 조회: 총금액 계산은 서버가 함
        q = unpack(await call("get_accommodation_details", stay_id="S03", check_in="2026-12-19", nights=2, guests=2))
        assert q["total_price"] == 99000 + 109000
        # 예약: 동의 없음 거절 → 동의 후 생성 → 같은 요청 반복은 중복 생성 없음 → 마지막 객실 소진 후 만실
        book = dict(stay_id="S03", check_in="2026-12-19", nights=1, guests=2)
        assert unpack(await call("create_booking", **book, consent=False, request_id="r1"))["booked"] is False
        first = unpack(await call("create_booking", **book, consent=True, request_id="r1"))
        assert first["booked"] is True and first["status"] == "예약 확정(가상)"
        again = unpack(await call("create_booking", **book, consent=True, request_id="r1"))
        assert again["booking_id"] == first["booking_id"] and again["duplicate"] is True
        other = unpack(await call("create_booking", **book, consent=True, request_id="r2"))
        assert other["booked"] is False and other["error"] == "만실"
        after = unpack(await call("search_accommodations", **cond))
        assert "S03" not in [r["stay_id"] for r in after["results"]]  # 예약 후 잔여 객실 반영
        print("PASS: 실제 MCP 도구 6개·가상 메일 발송·본인 예약만 조회·싼 순 검색·예약 조회·가까운 순 검색·결과 없음·동의 거절·예약 생성·중복 방지·만실")

    # 경계 조건은 처리 함수를 직접 시험. 실제 MCP 전송 시험과 구분함.
    import mcp_server as server
    assert server.TODAY == config.TODAY and server.PLACES == config.PLACES  # 설정과 데이터 일치
    assert "최대 인원" in server.quote("S01", "2026-12-19", 1, 3)["error"]
    assert server.quote("S01", "2026-12-18", 1, 1)["error"] == "날짜·박수·인원 확인 필요"  # 과거 날짜
    assert server.quote("S01", "2026-12-21", 1, 1)["error"] == "판매하지 않는 날짜"
    assert server.quote("S08", "2026-12-19", 2, 2)["error"] == "만실"  # 둘째 날 만실
    assert "error" in server.quote("S01", "12월19일", 1, 1)  # 형식이 틀린 날짜는 거절
    print("PASS: 서버 규칙 단독 시험 5건(인원 초과·과거 날짜·미판매 날짜·연박 중 만실·날짜 형식). 모델 시험 아님.")


if __name__ == "__main__":
    asyncio.run(main())
