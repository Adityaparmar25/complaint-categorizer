"""Generate a 40-row completely fictional Smart Meter sample workbook."""

from __future__ import annotations

from pathlib import Path
import sys

import pandas as pd


SHEET_NAME = "Complaint Details Report"
DEFAULT_OUT_PATH = Path("data/sample/fictional_sample.xlsx")

COLUMNS = [
    "COMPLAINT_NO",
    "COMPLAINT_TYPE",
    "COMPLAINT_SUBTYPE",
    "CONSUMER_NAME",
    "CUSTOMER_ACCOUNT_NO",
    "LANDMARK",
    "COMPLAINT_DETAILS",
    "COMPLAINT_STATUS_AS_ON_SELECTED_DATE",
    "CREATE_DATE",
    "CREATED_TIME",
    "REGISTERED_BY",
    "CLOSING_DETAILS",
    "CLOSING_DATE",
    "CLOSED_BY_COMPLAINT",
    "SOURCE_OF_COMPLAINT",
    "AREA_TYPE",
    "AREA",
    "SECTION",
    "SUBDIVISION",
    "DIVISION",
    "CIRCLE",
    "ZONE",
    "DISCOM",
    "SLA_TIME",
    "ESTIMATE TIME OF CLOSURE",
    "USER RESPONSIBLE",
    "USER_RESPONSIBLE_ROLE",
    "SM VENDOR",
    "SM UNIQUEID",
    "COMPLAIN_TIME_TAKEN_HHMM",
    "FRT_NAME",
    "FRT_MOBILE",
    "REOPEN_COMPLAINT",
    "REOPEN_DATE",
    "FAULT_ID",
    "FAULT_SUBTYPE",
    "ESCALATED_LEVEL",
    "ESCALATED_ROLE",
    "ESCALATED_DATE",
]

# 40 fictional complaints:
# - 21 familiar smart-meter complaints aligned with core categories (Hinglish & English)
# - 6 ambiguous / short complaints (for Review Recommended)
# - 13 novel complaints across 2 distinct issue types (7 solar net-metering export sync + 6 keypad/tamper beep alarm)
FICTIONAL_COMPLAINTS: list[tuple[str, str]] = [
    # Familiar (21)
    ("Recharged But Balance Not Updated", "Consumer recharged Rs 500 online but balance not updated in smart meter, kindly check."),
    ("Recharged But Balance Not Updated", "Consumer ne kal 1000 ka recharge kiya hai par meter mein balance update nahi hua hai."),
    ("Recharged But Balance Not Updated", "Prepaid recharge done yesterday, amount deducted from account but balance not updated on meter."),
    ("Recharged But Balance Not Updated", "Consumer ke anusaar recharge karne ke baad bhi meter balance zero show kar raha hai."),
    ("BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)", "Balance is positive in smart meter but power supply is disconnected at consumer premises, kindly restore."),
    ("BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)", "Consumer ka balance positive hai par ghar ki light band hai aur power not available."),
    ("BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)", "Prepaid balance positive Rs 450, power available in meter display but supply disconnected."),
    ("BALANCE POSITIVE , POWER available in meter but power not available (DISCONNECTED)", "Meter mein positive balance hone ke bawjood light disconnected hai, please reconnect."),
    ("Meter Non-Communicating", "Smart meter is non communicating since last 5 days, daily data not updating on portal."),
    ("Meter Non-Communicating", "Consumer ka smart meter non communicating dikha raha hai aur signal offline hai."),
    ("Meter Non-Communicating", "Meter not communicating with HES server, last communication date was 4 days ago."),
    ("Meter Burnt", "Smart meter burnt completely with smoke coming out from meter box, urgent replacement needed."),
    ("Meter Burnt", "Consumer ka smart meter jal gaya hai aur terminal se spark aa raha hai."),
    ("Meter Burnt", "Meter burnt due to short circuit at incoming phase wire, supply off."),
    ("No Display/Display Faulty", "Smart meter display is completely blank and no digits visible on LCD screen."),
    ("No Display/Display Faulty", "Meter display faulty hai, screen par kuch bhi reading show nahi ho rahi."),
    ("Login Issue(In Mobile App)", "Consumer unable to login in mobile app, showing invalid password error repeatedly."),
    ("Login Issue(In Mobile App)", "Smart meter mobile app mein login issue aa raha hai, OTP nahi aa raha."),
    ("Bill Not Generated", "Monthly bill not generated for smart meter connection since last two months."),
    ("Sudden Deduction Happen", "Sudden deduction of Rs 600 happened overnight from prepaid smart meter balance without heavy load."),
    ("Excess/Less Charge Deduction Related", "Daily fixed charge deduction is higher than sanctioned load tariff, excess deduction complaint."),
    # Ambiguous / Short (6)
    ("Ambiguous / Review", "Light issue"),
    ("Ambiguous / Review", "Check meter"),
    ("Ambiguous / Review", "Recharge done and light came for 2 minutes then meter tripped and mobile app stopped responding."),
    ("Ambiguous / Review", "Balance kat gaya aur meter seal bhi loose lag rahi hai aur voltage kam aa raha hai."),
    ("Ambiguous / Review", "Meter shifted last week, now SMS nahi aa raha aur old bill adjustment pending hai."),
    ("Ambiguous / Review", "Power fluctuation ke baad meter display dim ho gaya aur app offline dikh raha hai."),
    # Novel Issue Type 1: Solar Net-Metering Export Sync Failure (7)
    ("Novel: Solar Net-Metering Export Sync", "Rooftop solar net metering export units not syncing in smart meter bidirectional register."),
    ("Novel: Solar Net-Metering Export Sync", "Solar panel export generation units missing from smart meter net metering portal."),
    ("Novel: Solar Net-Metering Export Sync", "Solar inverter feeding grid but smart meter export kWh register stuck at zero."),
    ("Novel: Solar Net-Metering Export Sync", "Rooftop solar net metering bidirectional sync failed after smart meter firmware update."),
    ("Novel: Solar Net-Metering Export Sync", "Solar export credit not reflecting in net metering smart meter monthly ledger."),
    ("Novel: Solar Net-Metering Export Sync", "Solar rooftop net metering export reading mismatch between inverter app and smart meter."),
    ("Novel: Solar Net-Metering Export Sync", "Grid solar export units showing zero on net metering smart meter display."),
    # Novel Issue Type 2: Smart Meter Keypad / Tamper Beep Alarm (6)
    ("Novel: Keypad & Tamper Beep Alarm", "Smart meter keypad buttons jammed and tamper buzzer alarm beeping loudly all night."),
    ("Novel: Keypad & Tamper Beep Alarm", "Keypad token entry unresponsive on smart meter while tamper beep alarm keeps ringing."),
    ("Novel: Keypad & Tamper Beep Alarm", "Continuous tamper buzzer beep alarm on smart meter even though cover is sealed."),
    ("Novel: Keypad & Tamper Beep Alarm", "Smart meter keypad frozen and false tamper beep alarm triggering every 10 minutes."),
    ("Novel: Keypad & Tamper Beep Alarm", "Keypad press not registering recharge token and tamper buzzer alarm beeping continuously."),
    ("Novel: Keypad & Tamper Beep Alarm", "False tamper alarm beep sound from smart meter keypad unit disturbing household."),
]


def create_fictional_sample(out_path: Path = DEFAULT_OUT_PATH) -> Path:
    """Create the 40-row fictional Smart Meter Excel file matching raw headers."""
    rows: list[dict[str, object]] = []
    for idx, (subtype, details) in enumerate(FICTIONAL_COMPLAINTS, start=1):
        row: dict[str, object] = {col: "" for col in COLUMNS}
        row["COMPLAINT_NO"] = f"FICT-SM-{idx:04d}"
        row["COMPLAINT_TYPE"] = "Smart Meter (Fictional)"
        row["COMPLAINT_SUBTYPE"] = subtype
        row["CONSUMER_NAME"] = f"Fictional Consumer {idx:02d}"
        row["CUSTOMER_ACCOUNT_NO"] = f"990000{idx:04d}"
        row["LANDMARK"] = f"Sector {(idx % 10) + 1}, Sample Nagar"
        row["COMPLAINT_DETAILS"] = details
        row["COMPLAINT_STATUS_AS_ON_SELECTED_DATE"] = "OPEN"
        row["CREATE_DATE"] = "2026-12-01"
        row["CREATED_TIME"] = f"{8 + (idx % 12):02d}:{(idx * 7) % 60:02d}:00"
        row["SOURCE_OF_COMPLAINT"] = "Sample Generator"
        row["AREA_TYPE"] = "URBAN"
        row["DISCOM"] = "SAMPLE_DISCOM"
        row["SM VENDOR"] = f"VENDOR_{(idx % 3) + 1}"
        row["SM UNIQUEID"] = f"SM-FICT-{10000 + idx}"
        row["FRT_NAME"] = f"Sample Technician {(idx % 5) + 1}"
        row["FRT_MOBILE"] = f"90000000{idx:02d}"
        rows.append(row)

    df = pd.DataFrame(rows, columns=COLUMNS)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(out_path, engine="openpyxl") as writer:
        df.to_excel(writer, sheet_name=SHEET_NAME, index=False)
    return out_path


def main() -> int:
    """CLI entrypoint."""
    out_path = create_fictional_sample()
    print(f"Created fictional sample workbook ({len(FICTIONAL_COMPLAINTS)} rows): {out_path}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
