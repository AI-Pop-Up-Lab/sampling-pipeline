This document details exactly what needs to run when, and in what order.

1. Run ``biography.py``, where the ``populate_panel()`` function resides. This will drop out our attrition rate and repopulate the panel, regenerating the biography. 
2. Run ``main.py``, with the relevant parameters. This is where the news will be downloaded and survey run, then outputting a snapshot in the snapshots folder and the active panel in the panels folder.
3. Then run ``voteframe`` (not in this repo) to extend the frame with our predictions.