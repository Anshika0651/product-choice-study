// Paste into Extensions > Apps Script inside an empty Google Sheet.
// Deploy > New deployment > Web app. Execute as: Me. Who has access: Anyone.
// Copy the web app URL into ENDPOINT in index.html.
function doPost(e) {
  const lock = LockService.getScriptLock();
  lock.waitLock(20000);
  try {
    const rows = JSON.parse(e.postData.contents);
    const sheet = SpreadsheetApp.getActiveSpreadsheet().getSheets()[0];
    const keys = ["sid","code","session","round","budget","w_battery","w_sound","w_nc","w_comfort","w_price",
      "label","labelled_position","chosen_position","chosen_id","chose_labelled","ms",
      "p1","p2","p3","p4","satisfaction","regret"];
    if (sheet.getLastRow() === 0) sheet.appendRow(keys);
    const values = rows.map(r => keys.map(k => {
      const v = r[k] === undefined ? "" : r[k];
      // stop typed text from being read as a spreadsheet formula
      return typeof v === "string" && /^[=+\-@]/.test(v) ? "'" + v : v;
    }));
    sheet.getRange(sheet.getLastRow() + 1, 1, values.length, keys.length).setValues(values);
    return ContentService.createTextOutput(JSON.stringify({ok: true}))
      .setMimeType(ContentService.MimeType.JSON);
  } finally {
    lock.releaseLock();
  }
}
