# data/passages/

Ten fixed test passages for Phases 3–9. Keep them unchanged, so before/after comparisons stay honest.

They were written for this project in a textbook style (not copied from any textbook), and their facts follow the standard school syllabus. Word counts and Flesch-Kincaid (FK) grades were measured with `textstat`.

| File | Subject | Class | Topic | Words | FK grade |
|---|---|---|---|---|---|
| 01.txt | Science | 6 | Photosynthesis | 234 | 6.1 |
| 02.txt | Science | 5 | The water cycle | 247 | 4.6 |
| 03.txt | Science | 8 | Friction | 266 | 5.4 |
| 04.txt | Science | 9 | The cell | 264 | 6.1 |
| 05.txt | Social science (history) | 6 | The Harappan cities | 269 | 6.2 |
| 06.txt | Social science (civics) | 8 | The Constitution of India | 267 | 8.5 |
| 07.txt | Social science (geography) | 7 | The monsoon in India | 279 | 4.7 |
| 08.txt | English (story) | 5 | The library trolley | 266 | 3.5 |
| 09.txt | English (biography) | 8 | Kalpana Chawla | 263 | 7.1 |
| 10.txt | English (story) | 6 | The lantern by the bridge | 267 | 4.1 |

Use the Class column as `--grade` when running a passage, for example `kalike run --passage data/passages/04.txt --grade 9`.
