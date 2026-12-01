| Model (service) | Accuracy (all) | Valid cmds | Paraphrases | Invalid rejected | Median / max latency (s) | Mean tokens in/out | Cost per call (USD, paid list price) |
|---|---|---|---|---|---|---|---|
| qwen2.5:3b (Ollama, local CPU) | 20/29 | 7/14 | 5/6 | 8/9 | 1.13 / 6.4 | 1412/61 | $0 (local) |
| gemini-3.1-flash-lite (Google AI Studio) | 29/29 | 14/14 | 6/6 | 9/9 | 1.64 / 6.8 | 1444/94 | $0.000502 (free tier: $0) |
| gemini-3.5-flash-lite (Google AI Studio) | 28/29 | 13/14 | 6/6 | 9/9 | 2.43 / 112.4 | 1444/88 | $0.000655 (free tier: $0) |

Failures:
- gemini-3.5-flash-lite: "now go to the other chair" -> `[CMD] goto_object class=chair color=any` (goto None chair) 
- qwen2.5:3b: "turn left" -> `[CMD] actions=turn(-90 deg) n=1` (angle -90.0) 
- qwen2.5:3b: "sidestep to the left for two seconds" -> `[CMD] actions=move(vx=0.0, vy=-0.5, 2.0 s) n=1` (move signs 0.0,-0.5,0.0) 
- qwen2.5:3b: "walk forward for three seconds, then turn back" -> `[CMD] actions=move(vx=0.8, 3.0 s) n=1` (types move) 
- qwen2.5:3b: "turn right 90 degrees, walk forward 2 seconds and then turn left 90 degrees" -> `[CMD] actions=turn(90 deg), move(vx=0.8, 2.0 s), turn(-90 deg) n=3` (angle 90.0) 
- qwen2.5:3b: "about face!" -> `[CMD] actions=turn(360 deg) n=1` (angle 360.0) 
- qwen2.5:3b: "please walk over to the stop sign" -> `[CMD] actions=move(vx=0.8, 2.0 s) n=1` (types move) 
- qwen2.5:3b: "do that again, but slower" -> `[CMD] actions=move(vx=0.4, 3.0 s) n=1` (duration 3.0) 
- qwen2.5:3b: "now go to the other chair" -> `[CMD] goto_object class=chair color=any` (goto None chair) 
- qwen2.5:3b: "sila jalan ke depan" -> `[CMD] actions=move(vx=0.8, 2.0 s) n=1` (accepted invalid request) 
