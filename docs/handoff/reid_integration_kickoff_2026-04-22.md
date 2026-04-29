# reid integration kickoff 2026-04-22

## confirmed truths
- ReID runtime exists at D:\orchard_farmer_group1\reid\runtime
- current runtime entry is run_case_offline.py
- current tracking adapter confirmed in code path is naive IoU, not confirmed ByteTrack
- handoff recommended external-best checkpoint is runtime_checkpoint_config.external_best.json
- current code default checkpoint config remains runtime_checkpoint_config.json
- detector is no longer the active training focus; detector delivery becomes the upstream input for ReID integration

## next task
- inspect runtime entry, checkpoint config, and case input structure
- decide how to connect detector delivery outputs into ReID runtime without reopening detector work
