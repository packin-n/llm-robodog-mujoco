| # | Target | Start (x,y,yaw) | Situation | Detected | Right object | Result | t (s) | d (m) | Contact |
|---|---|---|---|---|---|---|---|---|---|
| 0 | green chair | (0,0,0) | both chairs visible: disambiguation | True | True | SUCCESS | 7.2 | 0.67 | no |
| 1 | red chair | (0,0,0) | both chairs visible: disambiguation | True | True | SUCCESS | 6.0 | 0.64 | no |
| 2 | blue chair | (0,0,0) | not initially visible (left) | True | True | SUCCESS | 9.5 | 0.7 | no |
| 3 | orange sports ball | (0,0,0) | not initially visible (behind) | True | True | SUCCESS | 11.4 | 0.58 | no |
| 4 | blue sports ball | (0,0,0) | not initially visible (right-rear) | True | True | SUCCESS | 18.9 | 0.62 | no |
| 5 | red stop sign | (0,0,0) | not initially visible (behind) | True | True | SUCCESS | 15.3 | 0.67 | no |
| 6 | green chair | (1,-2,90) | side start, red chair closer | True | True | SUCCESS | 8.7 | 0.56 | yes |
| 7 | red chair | (-1,1,-45) | diagonal start | True | True | SUCCESS | 7.9 | 0.65 | no |
| 8 | orange sports ball | (1,1,180) | facing target | True | True | SUCCESS | 6.7 | 0.64 | no |
| 9 | red stop sign | (0,1.5,-90) | target at side | True | True | SUCCESS | 8.5 | 0.65 | no |
| 10 | blue chair | (2,0,180) | far start | True | True | SUCCESS | 22.1 | 0.58 | no |
| 11 | blue sports ball | (-1.5,-1,90) | not visible (behind right) | True | True | SUCCESS | 16.0 | 0.61 | no |
| 12 | purple chair | (0,0,0) | negative: object does not exist | n/a | n/a | FAIL (not-found-after-full-turn) | 18.3 | n/a | no |

Detection accuracy: 12/12; grounding accuracy: 12/12; approach success: 12/12; mean d (success): 0.63 m; mean time (success): 11.5 s; trials with contact: 1/13
