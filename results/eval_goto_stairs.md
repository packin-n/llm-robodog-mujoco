| # | Target | Start (x,y,yaw) | Situation | Detected | Right object | Result | t (s) | d (m) | Contact |
|---|---|---|---|---|---|---|---|---|---|
| 0 | red stop sign | (0,0,0) | on the landing: climb six steps | True | True | SUCCESS | 9.3 | 0.6 | no |
| 1 | green chair | (0,0,0) | past the descending flight: up and over | True | True | SUCCESS | 69.2 | 0.68 | no |
| 2 | orange sports ball | (0,0,0) | past the flight, small target | True | True | SUCCESS | 80.8 | 0.54 | no |
| 3 | red chair | (0,0,0) | furthest target, past the flight | True | True | SUCCESS | 83.7 | 0.75 | no |
| 4 | red stop sign | (1.2,0,0) | start at the foot of the stairs | True | True | SUCCESS | 6.1 | 0.64 | no |
| 5 | green chair | (6.6,0,0) | start past the flight (flat ground) | True | False | SUCCESS | 14.5 | 0.75 | no |
| 6 | purple chair | (0,0,0) | negative: object does not exist | n/a | n/a | FAIL (not-found-after-full-turn) | 100.8 | n/a | no |

Detection accuracy: 6/6; grounding accuracy: 5/6; approach success: 6/6; mean d (success): 0.66 m; mean time (success): 43.9 s; trials with contact: 0/7
