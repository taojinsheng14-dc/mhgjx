# Offline shop recognition probe

Run with the toolbox virtual environment:

```powershell
.\.venv\Scripts\python.exe shop_match_probe.py failures/failure_20261126_110205.png templates/活动弹窗标题_每日活动.png --roi 965 24 1669 156
```

The local screenshot must exist. ROI coordinates are screenshot pixels, with
exclusive right and bottom bounds. The tool reports file decode time separately
from warmed-up matching time, plus score and the best box in full-image pixels.
It never connects to ADB, changes a workflow, or clicks.

The commercial DLL's verified path reads two images and calls OpenCV template
matching followed by min/max lookup. This independent probe uses normalized
correlation; it does not claim to reproduce the commercial caller, its matching
mode selection, capture pipeline, or recovery logic.
