"""Print or email the totals for one finished UTC day.

Usage (from server/):
    .venv/bin/python -m scripts.daily_summary [--day YYYY-MM-DD] [--send]
"""
import argparse
import asyncio
from datetime import UTC, date, datetime, timedelta

from app.lib import heatmaps
from app.lib.json_store import create_store
from app.routers import notify, predictions

CHANGE = {"low": "lower than usual", "high": "higher than usual"}


def duration(minutes: float) -> str:
    hours, minutes = divmod(round(minutes), 60)
    return f"{hours} h {minutes} min" if hours else f"{minutes} min"


def compose(day: date, routine: dict, observed_seconds: float, visits: dict) -> tuple[str, str]:
    today, changes, usual = routine["days"][0], routine["changes"], routine["usual"]

    def compared(name):
        if changes is None:
            return ""
        verdict = CHANGE.get(changes.get(name), "normal")
        return f", {verdict} (usually about {duration(usual[name])})" if name in usual else f", {verdict}"

    lines = [f"UTC day {day}", ""]
    if not today["hours"]:
        headline = "no activity data"
        lines.append("No hour was observed for long enough to count. Check the camera and the Pi.")
    else:
        if changes is None:
            headline = "daily totals"
        else:
            headline = ", ".join(f"{name} {CHANGE[change]}" for name, change in changes.items()) or "a usual day"
        lines += [
            f"Feeding: {duration(today['feeding'])}{compared('feeding')}",
            f"Moving: {duration(today['moving'])}{compared('moving')}",
            f"Motion level: {today['motion']:.2f}{compared('motion')}",
            f"No rabbit seen: {duration(today['unseen'])}",
            f"These totals cover {today['hours']} of 24 hours.",
        ]
    lines.append(f"Not observed: {duration(max(0, 24 * 60 - observed_seconds / 60))}")

    if visits["zones"]:
        # A clip from a moved camera is also in `clips` or `held`, but its visits aren't counted.
        used = len(visits["clips"]) + visits["held"] - visits["moved"]
        lines += ["", f"Zone visits in {used} of {visits['total']} recorded clips:"]
        lines += [f"  {name.replace('_', ' ')}: {zone['visits']}" for name, zone in visits["zones"].items()]

    lines.append("")
    if today["hours"] and changes is None:
        lines.append(f"Still learning the routine: {routine['compared']} of the 5 earlier days it needs.")
    if changes and changes.get("feeding") == "low":
        lines.append("Check that the rabbits are eating.")
    lines.append("The model makes mistakes and misses some meals, mostly at night. Totals are for all rabbits together.")
    return f"burrowd: {headline}", "\n".join(lines) + "\n"


async def summarize(day: date) -> tuple[str, str]:
    routine = await predictions.daily_routine(day)
    log = await create_store(predictions.ACTIVITY, f"{day}.json", {}).read()
    visits = heatmaps.daily(day, await heatmaps.zone_store.read())
    return compose(day, routine, sum(row["seconds"] for row in log.values()), visits)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--day", type=date.fromisoformat, default=datetime.now(UTC).date() - timedelta(days=1),
                        help="UTC day, yesterday by default")
    parser.add_argument("--send", action="store_true", help="email the summary to NOTIFY_TO")
    args = parser.parse_args()
    subject, text = asyncio.run(summarize(args.day))
    if not args.send:
        print(f"Subject: {subject}\n\n{text}", end="")
        return
    if not notify.is_configured():
        raise SystemExit("Set EMAIL_USER, EMAIL_PASS and NOTIFY_TO in data/.env")
    notify.send_email(subject, text)


if __name__ == "__main__":
    main()
