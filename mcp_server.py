"""[변경] 강릉 가상 숙소 MCP 서버. 수업 주문 서버(lookup·get_order·refund_rules) 구조를 유지함.
직접 실행하지 않음. project.py 또는 test_server.py가 실제 MCP 연결로 띄움.
데이터는 data/stays.json을 읽고, 새 예약과 객실 차감은 실행 중 메모리에만 남음(실제 예약·결제 없음).
"""
import json
from pathlib import Path
from fastmcp import FastMCP

mcp = FastMCP("stay-project")
DATA = json.loads((Path(__file__).parent / "data/stays.json").read_text(encoding="utf-8"))
TODAY, PLACES = DATA["today"], DATA["places"]
STAYS, BOOKINGS = DATA["stays"], DATA["bookings"]
NEW_BOOKINGS = {}  # request_id → 예약. 같은 요청이 반복돼도 한 번만 만듦
SENT_EMAILS = []  # [변경] 가상 발송 기록. 프로세스 종료 시 소멸, 실제 메일은 보내지 않음
SESSION_CUSTOMER = "person1"  # 서버가 정한 가상 로그인 사용자. 모델 인자로 바꾸지 않음(수업 ch9와 같음)


def quote(stay_id, check_in, nights, guests):
    """숙소·날짜·인원 조건을 서버가 직접 검사하고 총금액을 계산한다."""
    key = stay_id.strip().upper()
    stay = STAYS.get(key)
    if stay is None:
        return {"error": "없는 숙소 ID", "stay_id": key}
    if nights < 1 or guests < 1 or check_in < TODAY:
        return {"error": "날짜·박수·인원 확인 필요", "stay_id": key}
    if stay["max_guests"] < guests:
        return {"error": f"최대 인원 {stay['max_guests']}명 초과", "stay_id": key}
    if check_in not in stay["rates"]:  # [변경] 날짜 형식이 틀려도 여기서 걸림
        return {"error": "판매하지 않는 날짜", "stay_id": key}
    days = [d for d, rate in stay["rates"].items() if d >= check_in][:nights]  # 입실일부터 연박 날짜(데이터는 날짜 순)
    if len(days) < nights:
        return {"error": "판매하지 않는 날짜", "stay_id": key}
    if any(stay["rates"][d]["rooms"] < 1 for d in days):
        return {"error": "만실", "stay_id": key}
    return {"stay_id": key, "name": stay["name"], "area": stay["area"], "check_in_date": check_in, "dates": days,
            "nights": nights, "guests": guests, "nightly": [stay["rates"][d]["price"] for d in days],
            "total_price": sum(stay["rates"][d]["price"] for d in days), "check_in_time": stay["check_in"],
            "rule": stay["rule"], "cancel": stay["cancel"], "data": "가상 데이터 기준"}


@mcp.tool
def get_booking(booking_id: str) -> dict:
    """예약번호로 기존 예약의 숙소·위치·날짜·인원·상태를 조회한다."""
    key = booking_id.strip().upper()
    booking = BOOKINGS.get(key)
    if booking is None:
        return {"error": "없는 예약번호", "booking_id": key}
    if booking["customer_id"] != SESSION_CUSTOMER:
        return {"error": "조회할 수 없는 예약", "booking_id": key}
    return {"booking_id": key, **booking}


@mcp.tool
def list_bookings(customer_id: str) -> dict:
    """회원 ID로 그 회원의 예약번호·숙소·위치·상태 목록을 조회한다."""
    if customer_id != SESSION_CUSTOMER:  # [변경] 수업 list_orders 구조. 해당 예약자(로그인 회원)가 아니면 빈 목록
        return {"customer_id": customer_id, "bookings": []}
    return {"customer_id": customer_id, "bookings": [
        {"booking_id": k, "stay_name": v["stay_name"], "area": v["area"], "check_in_date": v["check_in_date"], "status": v["status"]}
        for k, v in BOOKINGS.items() if v["customer_id"] == customer_id]}


@mcp.tool
def search_accommodations(location: str, check_in: str, nights: int, guests: int, budget: int, order: str = "가까운 순") -> dict:
    """현재 위치(기준 장소)에서 날짜·인원·1박 예산에 맞는 빈 객실을 가까운 순 또는 싼 순으로 검색한다."""
    if location not in PLACES:
        return {"error": "기준 장소가 아님", "places": PLACES}
    results = []
    for stay_id, stay in STAYS.items():
        q = quote(stay_id, check_in, nights, guests)
        if "error" not in q and max(q["nightly"]) <= budget:
            results.append({**q, "minutes": stay["minutes"][location]})
    picked = []
    while results and len(picked) < 5:  # [변경] 교재 max(key=lambda) 방식: 가장 가까운(싼) 숙소를 하나씩 꺼냄
        if order == "싼 순":
            best = min(results, key=lambda r: r["total_price"])
        else:
            best = min(results, key=lambda r: r["minutes"])
        picked.append(best)
        results = [r for r in results if r["stay_id"] != best["stay_id"]]
    return {"location": location, "order": order, "results": picked, "data": "가상 데이터 기준"}


@mcp.tool
def get_accommodation_details(stay_id: str, check_in: str, nights: int, guests: int) -> dict:
    """선택한 숙소의 총금액·입실 시간·이용 제한·취소 조건과 현재 예약 가능 여부를 조회한다."""
    return quote(stay_id, check_in, nights, guests)


def booking_rules(stay_id, check_in, nights, guests, consent, request_id):
    """서버의 예약 처리 함수. 모델 없이도 동의·만실·중복 조건을 시험할 수 있게 분리함."""
    if request_id in NEW_BOOKINGS:  # 같은 승인 요청 반복 → 기존 결과 반환
        return {**NEW_BOOKINGS[request_id], "duplicate": True}
    if not consent:
        return {"booked": False, "note": "사용자 동의 없음"}
    q = quote(stay_id, check_in, nights, guests)  # 동의 후 잔여 객실·조건 재확인
    if "error" in q:
        return {"booked": False, **q}
    for day in q["dates"]:  # 예약한 날짜마다 잔여 객실 1 차감
        rate = STAYS[q["stay_id"]]["rates"][day]
        rate["rooms"] = rate["rooms"] - 1
    result = {"booked": True, "booking_id": f"VB-{len(NEW_BOOKINGS)+1:04d}", "status": "예약 확정(가상)",
              "customer_id": SESSION_CUSTOMER, **q}
    NEW_BOOKINGS[request_id] = result
    return result


@mcp.tool
def create_booking(stay_id: str, check_in: str, nights: int, guests: int, consent: bool, request_id: str) -> dict:
    """사용자가 명시적으로 동의한 경우에만 가상 예약을 만든다. 실제 결제·예약은 하지 않는다."""
    return booking_rules(stay_id, check_in, nights, guests, consent, request_id)


@mcp.tool
def send_email_tool(to: str, subject: str, body: str) -> dict:
    """지정한 주소로 이메일을 보내는 도구(프로토타입). 실제 발송은 하지 않는다."""
    SENT_EMAILS.append({"to": to, "subject": subject, "body": body})  # [변경] 수업 project_3 send_email_tool을 MCP 도구로
    return {"sent": True, "to": to, "subject": subject, "note": "가상 발송(실제 메일 아님)"}


if __name__ == "__main__":
    mcp.run(show_banner=False)
