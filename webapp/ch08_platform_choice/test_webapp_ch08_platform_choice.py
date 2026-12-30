"""1인 개발 앱 출시 실전 8장 검증. `uv run pytest -q webapp/ch08_platform_choice` 로 실행한다.

experiments 모듈은 장마다 이름이 같아 import하지 않는다. 필요한 값은 모듈에서 직접 다시 계산하고,
results/ch08.json 이 지금 코드·데이터로 다시 낸 값과 같은지 대조한다. 네트워크 없이 돈다.
"""

import csv
import itertools
import json
from pathlib import Path

import pytest

import webapp_ch08_fees as F
import webapp_ch08_select as S

HERE = Path(__file__).parent
RESULTS = json.loads((HERE / "results" / "ch08.json").read_text(encoding="utf-8"))
SOURCES = json.loads((HERE / "data" / "sources_2026-12-30.json").read_text(encoding="utf-8"))
FEES = F.load_fees()
SOURCE_IDS = {f["id"] for f in SOURCES["facts"]}


# ---------- 출처와 데이터 파일 ----------

def test_every_fact_has_url_and_date():
    for f in SOURCES["facts"]:
        assert f["url"].startswith("https://"), f["id"]
        assert f["checked"] in ("2026-10-10", "2026-12-29", "2026-12-30"), f["id"]
        assert f["claim"], f["id"]


# 코드와 데이터에 쓰인 모든 근거 id가 sources 파일에 있는지. 조건 조합을 전수로 돌려 모든 분기의 id를 모은다
def test_every_source_id_used_in_code_and_data_exists():
    used = set()
    for ch in FEES["channels"]:
        used |= set(ch["sources"])
    for v in FEES["pg"].values():
        used |= set(v["sources"])
    used |= set(FEES["accounts"]["apple"]["sources"]) | set(FEES["accounts"]["google"]["sources"])
    used |= set(FEES["mac"]["sources"])
    for t in [S.Target(payment=p, pricing=pr, features=("push", "bluetooth", "camera"), has_mac=m,
                       devices_chosen_by_us=d)
              for p, pr, m, d in itertools.product(("none", "ads", "digital", "physical"),
                                                   ("free", "paid_app", "subscription"), (False, True), (False, True))]:
        for p in S.evaluate(t)["platforms"]:
            for i in p["items"]:
                used |= set(i["sources"])
    assert used - SOURCE_IDS == set()


def test_share_files_are_twelve_full_months_that_add_up():
    for name in S.COUNTRY_FILE.values():
        rows = list(csv.DictReader((S.SHARE_DIR / name).open(encoding="utf-8")))
        assert [r["month"] for r in rows][0] == "2025-10" and rows[-1]["month"] == "2026-09"
        assert len(rows) == 12
        for r in rows:
            # 안드로이드+iOS 합이 100%에 못 미치는 달은 기타 OS 몫. 0.01은 반올림 허용 오차
            assert 99.0 <= float(r["android"]) + float(r["ios"]) <= 100.01


# ---------- 수수료 계산 ----------

def test_one_payment_hand_calculation():
    """월 4,900원 한 건: 부가세 445원(4,900 ÷ 11), 남은 4,455원에 스토어 수수료, PG는 4,900원 전체에."""
    rows = {r["id"]: r for r in F.channel_table(4900, FEES)}
    assert rows["web_pg"]["vat"] == 445 and rows["web_pg"]["base"] == 4455
    # round()는 반올림. 166.6 -> 167, 668.2 -> 668, 1336.4 -> 1336
    assert rows["web_pg"]["pg_fee"] == 167 and rows["web_pg"]["net"] == 4288      # 4,900 × 0.034 = 166.6
    assert rows["gp_15_tier"]["store_fee"] == 668 and rows["gp_15_tier"]["net"] == 3786   # 4,455 × 0.15 = 668.2
    assert rows["apple_standard_sub"]["store_fee"] == 1336                            # 4,455 × 0.30 = 1,336.4
    assert rows["apple_sbp"]["net"] == rows["gp_15_tier"]["net"]


def test_alternative_billing_pays_both_fees():
    """대체 결제는 줄어든 스토어 수수료와 PG 수수료를 둘 다 낸다. 스토어 몫이 5%p 줄어도 PG 3.4%가 대부분을 도로 가져간다."""
    rows = {r["id"]: r for r in F.channel_table(4900, FEES)}
    alt = rows["gp_alt_billing_kr"]
    assert alt["store_fee"] > 0 and alt["pg_fee"] > 0
    # 5%p 감면(222.7원)에서 PG 3.4%(166.6원)를 빼면 56.1원
    assert alt["net"] == 3842 and alt["net"] - rows["gp_15_tier"]["net"] == 56


# 율을 모르면 0원 수수료로 착각하지 않고 net이 None으로 남아야 한다
def test_unverified_rate_stays_unknown_not_zero():
    r = F.split(10000, None, 0.0)
    assert r["net"] is None and r["unverified"]


def test_new_play_billing_keeps_subscription_total():
    """한국 새 구조의 플레이 결제 구독은 서비스 10% + 결제 5%라 합계가 전과 같은 15%다."""
    rows = {r["id"]: r for r in F.channel_table(4900, FEES)}
    assert rows["gp_kr_after_2026_12_31"]["net"] == rows["gp_15_tier"]["net"] == 3786


def test_subscription_blend_is_per_subscriber_share():
    assert F.blended_store_rate(0.30, 0.15, 0.0) == pytest.approx(0.30)
    assert F.blended_store_rate(0.30, 0.15, 1.0) == pytest.approx(0.15)
    # 0.6*0.30 + 0.4*0.15 = 0.24
    assert F.blended_store_rate(0.30, 0.15, 0.4) == pytest.approx(0.24)
    with pytest.raises(ValueError):
        F.blended_store_rate(0.30, 0.15, 1.2)


def test_fixed_costs_and_threshold():
    fc = F.fixed_costs(FEES, ["ios"], need_new_mac=True)
    assert fc["first_year_cash"] == 99 * FEES["assumptions"]["krw_per_usd"] + FEES["mac"]["krw"]
    assert F.fixed_costs(FEES, ["android"], need_new_mac=True)["first_year_cash"] == 25 * FEES["assumptions"]["krw_per_usd"]
    assert F.threshold_in_krw(FEES)["krw"] == 1_000_000 * FEES["assumptions"]["krw_per_usd"]
    # 올림 경계: 100/10 = 10건이면 딱 맞고, 101이면 11건
    assert F.subscribers_to_cover(100, 10, 1.0) == 10 and F.subscribers_to_cover(101, 10, 1.0) == 11


# ---------- 선택 도구 ----------

# 순서 고정, 점수·순위 필드 없음, 상태값이 세 가지 안에만 있음을 조합별로 확인
def test_order_never_changes():
    for mac, pay, feats in itertools.product((False, True), ("none", "digital", "physical"),
                                             ((), ("bluetooth",), ("push", "camera"))):
        r = S.evaluate(S.Target(has_mac=mac, payment=pay, features=feats))
        assert [p["platform"] for p in r["platforms"]] == ["web", "android", "ios"]
        for p in r["platforms"]:
            assert "score" not in p and "rank" not in p
            assert {i["status"] for i in p["items"]} <= {S.OK, S.NO, S.CHECK}


def test_no_mac_blocks_ios_only():
    r = S.evaluate(S.Target(has_mac=False))
    cand = {p["platform"]: p["candidate_now"] for p in r["platforms"]}
    assert cand == {"web": True, "android": True, "ios": False}
    r = S.evaluate(S.Target(has_mac=True))
    assert all(p["candidate_now"] for p in r["platforms"])


def test_bluetooth_on_guest_phones_blocks_web():
    r = S.evaluate(S.Target(features=("bluetooth",), devices_chosen_by_us=False, has_mac=True))
    web = r["platforms"][0]
    assert not web["candidate_now"]
    assert any(i["item"] == "블루투스 기기 연결" and i["status"] == S.NO for i in web["items"])


def test_paid_download_not_on_web():
    r = S.evaluate(S.Target(pricing="paid_app", has_mac=True))
    assert not r["platforms"][0]["candidate_now"]


# ---------- 결과 파일이 지금 코드와 같은가 ----------

def test_results_match_recomputation():
    assert RESULTS["e1_one_payment"] == F.channel_table(4900, FEES, 0.0)
    assert RESULTS["e2_monthly"]["gross"] == 4900 * 200
    assert RESULTS["e2_monthly"]["share_later_40"] == F.channel_table(4900 * 200, FEES, 0.4)
    assert RESULTS["e4_threshold"]["krw"] == F.threshold_in_krw(FEES)["krw"]
    for c in ("KR", "US", "JP", "WW"):
        assert RESULTS["e0_shares"][c] == S.load_share(c)
    assert RESULTS["e6_order"]["distinct_orders"] == [["web", "android", "ios"]]
