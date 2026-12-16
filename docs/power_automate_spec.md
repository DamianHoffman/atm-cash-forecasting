# Power Automate flow: monitoring alert (minimal specification)

Status: **a specification; to be built only if you have Power Automate access and permission to post in Teams.** Not built or tested by its author. Use public or non-confidential files only.

**Goal.** When the monitoring step writes a new `monitor_<date>.json` to a OneDrive/SharePoint folder, post a Teams message if the status is `ALERT` or `WARNING`.

**Before you start.** Run `python -m atmcast monitor` (writes `reports/monitoring/monitor_<date>.md` and `.json`) and copy both files to a folder such as `Documents/ATMOS/monitoring` (a sync client or a scheduled copy does this).

## Flow, step by step

1. **Trigger:** `When a file is created in a folder` (OneDrive for Business, or `When a file is created (properties only)` for SharePoint). Folder: `/ATMOS/monitoring`.
2. **Condition 1:** `Name` starts with `monitor_` **and** ends with `.json` (expression: `and(startsWith(triggerOutputs()?['body/Name'],'monitor_'), endsWith(triggerOutputs()?['body/Name'],'.json'))`). If no, end the flow.
3. **Get file content** (same connector), `File` = the trigger's `Id`.
4. **Parse JSON**, `Content` = the file content, schema:

```json
{
  "type": "object",
  "properties": {
    "as_of": {"type": "string"},
    "status": {"type": "string"},
    "forecast_flags": {"type": "array", "items": {"type": "string"}},
    "data_flags": {"type": "array", "items": {"type": "string"}},
    "accuracy": {"type": "array", "items": {"type": "object", "properties": {
      "model": {"type": "string"}, "wape": {"type": "number"}, "mase": {"type": "number"},
      "bias": {"type": "number"}, "n": {"type": "integer"}}}},
    "reference_wape": {"type": ["number", "null"]}
  }
}
```

5. **Condition 2:** `status` is not equal to `OK`.
6. **Create share link** for the matching `.md` report (same name with `.md`; skip this step if you do not need the link).
7. **Post message in a chat or channel** (Microsoft Teams): choose the channel and use

```
ATMOS forecast monitoring {as_of}: {status}
Forecast flags: @{join(body('Parse_JSON')?['forecast_flags'], ', ')}
Data flags: @{join(body('Parse_JSON')?['data_flags'], ', ')}
Model WAPE over 28 days: @{formatNumber(first(body('Parse_JSON')?['accuracy'])?['wape'], 'N1')}%
Report: <share link from step 6>
```

(`{as_of}` and `{status}` are the dynamic content fields of the Parse JSON action.) Test with a copy of `reports/monitoring/monitor_1998-01-11.json`, which has the status `ALERT`.

**Limits.** The flow only forwards what the pipeline computed; thresholds live in `src/atmcast/monitor.py` and are conventions to calibrate with Cash Management.
