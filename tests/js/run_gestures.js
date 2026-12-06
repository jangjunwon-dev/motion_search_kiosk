// tests/test_web_parity.py 용: JSON {config, frames:[{t, dets, poses}]} → 장면마다 이벤트 목록 (JSON)
const fs = require("fs");
const path = require("path");
const { GestureInterpreter, overlay } = require(path.join(__dirname, "..", "..", "web", "gestures.js"));

const input = JSON.parse(fs.readFileSync(process.argv[2], "utf8"));
const gi = new GestureInterpreter(input.config);
const out = input.frames.map((f) => {
  const events = gi.update(f.dets, f.t, f.poses);
  return { events, stable: gi.stableGesture, source: gi.cursorSource,
           overlay: overlay(f.dets, f.poses, gi.activeBox) };
});
process.stdout.write(JSON.stringify(out));
