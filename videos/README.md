# Gazebo & RViz Simulation Demo Videos

This folder contains the recorded end-to-end Gazebo 11 + MoveIt 1 + RViz + FlexBE demonstration videos for the Autonomous Chess-Playing Mobile Manipulator (ROS 1 Noetic).

> **Note on `.mp4` Hosting:** Because several high-resolution recordings exceed GitHub's 100 MB single-file limit (`10_R_diagonal_2steps_graveyard.mp4` is 156 MB; `2_R_diagonal_2steps_graveyard.mp4` is 103 MB), `.mp4` files are excluded from standard Git history via `.gitignore` and kept locally (and can be attached directly to [GitHub Releases](https://github.com/Eugeo101/limo-robot-play-chess-ROS1/releases)).

## Video Index

| # | Filename | Size | Scenario Demonstrated |
|---|---|---|---|
| 1 | `1_RH_normal_move.mp4` | 47 MB | Robot & Human normal opening moves + pure RGB-D camera confirmation |
| 2 | `2_R_diagonal_2steps_graveyard.mp4` | 103 MB | Robot 2-step diagonal capture (captured piece → right-side graveyard, attacker → square) |
| 3 | `3_H_2step_graveyard.mp4` | 61 MB | Human captures Robot piece + camera detection + Robot reply |
| 4 | `4_R_castling.mp4` | 2.8 MB | Robot castling (`O-O`) with FlexBE human-assist prompt & auto sync |
| 5 | `5_H_castling.mp4` | 67 MB | Human castling (`e8g8`) + camera detection |
| 6 | `6_R_promotion.mp4` | 34 MB | Robot pawn promotion (`e7 → e8` Queen swap) |
| 7 | `7_H_promotion.mp4` | 63 MB | Human interactive pawn promotion (`e2 → e1` `q/r/b/n`) + tight corner `h1→g2` reply |
| 8 | `8_R_win.mp4` | 50 MB | Robot Checkmate (`a1a8#`, `1-0`) + clean FlexBE `finished` outcome |
| 9 | `9_H_win.mp4` | 51 MB | Human Checkmate (`d8d1#`, `0-1`) + clean FlexBE & CLI finish |
| 10 | `10_R_diagonal_2steps_graveyard.mp4` | 156 MB | Full multi-turn match showing occlusion resolution, side scans & graveyard captures |
| 11 | `still_playing.mp4` | 572 KB | Continuous autonomous loop snapshot |
| 12 | `old_norm_g1f3.mp4` | 92 MB | Early MoveIt pick-and-place validation (`g1 → f3`) |
| 13 | `rviz_simulation.png` | 377 KB | RViz visualization (`/map`, `/scan`, 3D Chess Scene, ArUco Debug, 8×8 Grid Debug) |

![RViz Simulation Dashboard](rviz_simulation.png)
