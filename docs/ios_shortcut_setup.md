# ANKVERSE iPhone Bridge Shortcut Setup

## What This Bridge Does

ANKVERSE reads one JSON file from iCloud Drive:

```text
~/Library/Mobile Documents/com~apple~CloudDocs/ankverse_bridge.json
```

Your iPhone Shortcut writes that file every 15 minutes. ANKVERSE reads it on your Mac and stores a source=`ios` episode.

Screen Time app-level data is not available to Shortcuts. Use a manually maintained `top_apps` text block, or leave it as `[]`.

## Create The Shortcut

1. Open Shortcuts on iPhone.
2. Tap `+`.
3. Name the shortcut `ANKVERSE Bridge`.
4. Add action `Date`.
5. Add action `Format Date`.
6. Set format to `ISO 8601`.
7. Add action `Get Battery Level`.
8. Add action `Get Current Focus`.
9. Add action `Text`.
10. Paste this JSON template:

```json
{
  "timestamp": "FORMATTED_DATE",
  "screen_time_minutes": 0,
  "top_apps": [],
  "notifications_received": 0,
  "battery_level": BATTERY_LEVEL,
  "location_context": "home",
  "focus_mode": "FOCUS_MODE",
  "last_unlocks": 0
}
```

11. Replace `FORMATTED_DATE` with the formatted date variable.
12. Replace `BATTERY_LEVEL` with the battery level variable.
13. Replace `FOCUS_MODE` with the current focus variable.
14. Leave `top_apps` as `[]`, or manually edit it weekly:

```json
"top_apps": [
  {"app": "Instagram", "minutes": 34},
  {"app": "Safari", "minutes": 28}
]
```

15. Add action `Save File`.
16. Set file name to `ankverse_bridge.json`.
17. Set destination to `iCloud Drive`.
18. Turn off `Ask Where to Save`.
19. Turn on `Overwrite If File Exists`.

## Add Automation

1. Go to the `Automation` tab.
2. Tap `+`.
3. Choose `Time of Day`.
4. Pick a time.
5. Set repeat to `Daily`.
6. Add action `Run Shortcut`.
7. Choose `ANKVERSE Bridge`.
8. Turn off `Ask Before Running`.
9. Repeat with additional times if you want roughly 15-minute updates.

## Location Context

Shortcuts should not write precise coordinates. Use one of:

```text
home
work
other
travel
```

Edit the JSON Text action manually when your routine changes.

## Validation

After the Shortcut runs, confirm this file exists on your Mac:

```text
~/Library/Mobile Documents/com~apple~CloudDocs/ankverse_bridge.json
```

Valid example:

```json
{
  "timestamp": "2026-05-02T17:30:00+05:30",
  "screen_time_minutes": 142,
  "top_apps": [{"app": "Instagram", "minutes": 34}],
  "notifications_received": 18,
  "battery_level": 67,
  "location_context": "home",
  "focus_mode": "Do Not Disturb",
  "last_unlocks": 12
}
```
