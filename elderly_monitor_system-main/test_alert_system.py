"""
Alert System Verification Test
================================
Tests the AlertSystem WITHOUT needing a camera or physical actions.
Simulates dangerous activities and verifies alerts are triggered correctly.

Run with:
    python test_alert_system.py
"""

import sys
import os
sys.path.append(os.path.abspath(os.path.dirname(__file__)))

from datetime import datetime
from personalized_monitor import AlertSystem, UserProfile

# ─── ANSI Colors for pretty output ────────────────────────────────────────────
GREEN  = "\033[92m"
RED    = "\033[91m"
YELLOW = "\033[93m"
CYAN   = "\033[96m"
BOLD   = "\033[1m"
RESET  = "\033[0m"

def check(label, alert, expect_alert):
    """Print pass/fail for a single test case."""
    triggered = alert is not None
    passed = triggered == expect_alert

    status = f"{GREEN}✅ PASS{RESET}" if passed else f"{RED}❌ FAIL{RESET}"
    fired  = f"{RED}🔴 ALERT FIRED{RESET}"   if triggered else f"{GREEN}🟢 No alert{RESET}"

    reason = alert.get('reason', '') if alert else ''
    print(f"  {status} | {label}")
    print(f"         └─ {fired}" + (f" → {CYAN}{reason}{RESET}" if reason else ""))
    print()
    return passed

# ─────────────────────────────────────────────────────────────────────────────
def run_tests():
    print(f"\n{BOLD}{'='*60}{RESET}")
    print(f"{BOLD}     ALERT SYSTEM VERIFICATION TEST{RESET}")
    print(f"{BOLD}{'='*60}{RESET}\n")

    # ── Create a test user profile ─────────────────────────────────────────
    print(f"{CYAN}[Setup] Creating test user profile (Age 75, history of falls)...{RESET}\n")
    profile = UserProfile(
        user_id="test_user",
        age=75,
        medical_history=["history_of_falls", "heart_condition"]
    )

    alert_system = AlertSystem(profile)

    passed = 0
    total  = 0

    # ──────────────────────────────────────────────────────────────────────
    print(f"{BOLD}━━━ TEST GROUP 1: CRITICAL / HIGH-RISK ACTIVITIES ━━━{RESET}\n")

    # Test 1: Falling — should ALWAYS alert
    total += 1
    alert = alert_system.generate_alert("falling down", confidence=0.9, anomaly_score=0.9)
    passed += check("Falling down (conf=90%, anomaly=HIGH) → should ALERT", alert, expect_alert=True)

    # Reset cooldown for next test
    alert_system.last_alert_time = None

    # Test 2: Chest pain
    total += 1
    alert = alert_system.generate_alert("touch chest (stomachache/heart pain)", confidence=0.85, anomaly_score=0.8)
    passed += check("Chest pain (conf=85%, anomaly=HIGH) → should ALERT", alert, expect_alert=True)

    alert_system.last_alert_time = None

    # Test 3: Staggering
    total += 1
    alert = alert_system.generate_alert("staggering", confidence=0.82, anomaly_score=0.75)
    passed += check("Staggering (conf=82%, anomaly=HIGH) → should ALERT", alert, expect_alert=True)

    alert_system.last_alert_time = None

    # ──────────────────────────────────────────────────────────────────────
    print(f"{BOLD}━━━ TEST GROUP 2: NORMAL ACTIVITIES (no alert expected) ━━━{RESET}\n")

    # Add walking & sitting as "known normal" activities for this user
    profile.normal_activities["walking towards each other"] = 0.8
    profile.normal_activities["sit down"] = 0.9
    profile.normal_activities["stand up"] = 0.9

    # Test 4: Normal walking — should NOT alert
    total += 1
    alert = alert_system.generate_alert("walking towards each other", confidence=0.85, anomaly_score=0.1)
    passed += check("Normal walking (conf=85%, anomaly=LOW) → should NOT alert", alert, expect_alert=False)

    # Test 5: Sitting down — should NOT alert
    total += 1
    alert = alert_system.generate_alert("sit down", confidence=0.90, anomaly_score=0.05)
    passed += check("Sitting down (conf=90%, anomaly=LOW) → should NOT alert", alert, expect_alert=False)

    # ──────────────────────────────────────────────────────────────────────
    print(f"{BOLD}━━━ TEST GROUP 3: ANOMALY SCORE THRESHOLD ━━━{RESET}\n")

    alert_system.last_alert_time = None

    # Test 6: High anomaly score even for "normal" activity (e.g., unusual time)
    total += 1
    alert = alert_system.generate_alert("sit down", confidence=0.85, anomaly_score=0.8)
    passed += check("Sitting with HIGH anomaly score (0.8) → should ALERT", alert, expect_alert=True)

    alert_system.last_alert_time = None

    # Test 7: Low anomaly score, unknown activity
    total += 1
    alert = alert_system.generate_alert("play guitar", confidence=0.3, anomaly_score=0.2)
    passed += check("Unknown activity + LOW confidence (0.3) → should ALERT (unusual)", alert, expect_alert=True)

    # ──────────────────────────────────────────────────────────────────────
    print(f"{BOLD}━━━ TEST GROUP 4: COOLDOWN PROTECTION ━━━{RESET}\n")

    # Alert was just triggered — next one should be blocked (cooldown = 5 min)
    total += 1
    alert = alert_system.generate_alert("falling down", confidence=0.95, anomaly_score=0.95)
    passed += check("Falling during cooldown period → should NOT alert (spam protection)", alert, expect_alert=False)

    # ──────────────────────────────────────────────────────────────────────
    print(f"{BOLD}━━━ TEST GROUP 5: MOTION-BASED ALERTS (simulated) ━━━{RESET}\n")

    # Simulate what video_based_monitor does for stillness
    alert_system.last_alert_time = None

    # Simulate extended stillness via high anomaly score
    total += 1
    alert = alert_system.generate_alert("EXTENDED_STILLNESS", confidence=1.0, anomaly_score=0.75)
    passed += check("Extended stillness (30+ sec, anomaly=0.75) → should ALERT", alert, expect_alert=True)

    # ──────────────────────────────────────────────────────────────────────
    print(f"{BOLD}━━━ TEST GROUP 6: FALL BYPASSES COOLDOWN ━━━{RESET}\n")

    # Trigger a normal (non-critical) alert to set the global cooldown
    alert_system.last_alert_time = datetime.now()

    # Test: fall should STILL fire despite active cooldown (uses per-type 5s cooldown instead)
    total += 1
    alert = alert_system.generate_alert("falling", confidence=0.88, anomaly_score=0.9)
    passed += check("Fall detected while global cooldown active → should STILL ALERT", alert, expect_alert=True)

    # ──────────────────────────────────────────────────────────────────────
    print(f"{BOLD}━━━ TEST GROUP 7: LOWERED CONFIDENCE GATE ━━━{RESET}\n")

    alert_system.last_alert_time = None
    # Clear per-type cooldown so we can test the confidence gate cleanly
    alert_system._last_alert_by_type.pop("falling", None)

    # Test: fall with confidence 0.72 (previously blocked by 0.80 gate → now passes with 0.65 gate)
    total += 1
    alert = alert_system.generate_alert("falling", confidence=0.72, anomaly_score=0.4)
    passed += check("Fall with confidence=72% (above new 65% gate) → should ALERT", alert, expect_alert=True)

    # ──────────────────────────────────────────────────────────────────────
    print(f"{BOLD}{'='*60}{RESET}")
    color = GREEN if passed == total else YELLOW if passed > total // 2 else RED
    print(f"\n{color}{BOLD}  RESULT: {passed}/{total} tests passed{RESET}")

    if passed == total:
        print(f"{GREEN}  🎉 All tests passed! Alert system is working correctly.{RESET}")
    elif passed >= total // 2:
        print(f"{YELLOW}  ⚠️  Some tests failed. Check alert thresholds.{RESET}")
    else:
        print(f"{RED}  ❌ Multiple failures. Alert system needs attention.{RESET}")

    print(f"\n{BOLD}{'='*60}{RESET}\n")

    # ── Print full alert history ───────────────────────────────────────────
    print(f"{BOLD}Alert History ({len(alert_system.alert_history)} alerts logged):{RESET}")
    for i, a in enumerate(alert_system.alert_history, 1):
        print(f"  {i}. [{a['timestamp']}] {a['activity']} → {a['reason']}")
    print()

if __name__ == "__main__":
    run_tests()
