# Film storyboard

39 s, 1080 x 1350, 30 fps, 120 beats per minute (15 frames per beat). `timeline.js` is the source of truth for every time below; picture and sound are both computed from it.

| Beats | Time (s) | Screen | Camera | Caption |
|---|---|---|---|---|
| 0-4 | 0-2 | Minute plate turns the last 3 degrees, speckle snaps into 10:08 on beat 2 | Close, eases back | |
| 4-14 | 2-7 | Minute jumps on the beat | Back to the whole bench with the laser | Three plates of glass. / No hands, no display. |
| 14-24 | 7-12 | Time lapse, every video frame an exact minute | Closer | 720 minutes, 720 pictures. |
| 24-31 | 12-15.5 | 11:57, 11:58, 11:59, then 12:00: both plates turn | Close | |
| 31-40 | 15.5-20 | Minute plate leaves the beam and returns | Holds | Take one plate away: only grain. |
| 40-52 | 20-26 | Horse: one picture per half beat, then 15 pictures per stride, one stride in two beats | Far, then close | Two plates, one horse, 1887. |
| 52-64 | 26-32 | Earth turns, three lasers | Three lasers, then close | Three lasers, two plates. |
| 64-78 | 32-39 | Snow crystal grows (pictures 1 to 16 of the loop), holds | Straight on | Closing card from beat 71 |

- All pictures on the screen come from the live engine at real plate angles. In-between frames are the diffraction pattern at in-between angles.
- Not simulated in detail: while the minute plate slides out, its edge pixels are extended to fill the beam; from 1.3 plate radii on it counts as gone.
- Sound: synthesized in `sound.py`. Hoof beats fall on the pictures in which a foot touches down.
- Build: `sh film/make.sh`.
