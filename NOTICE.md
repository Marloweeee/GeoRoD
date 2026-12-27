# Source provenance

The upstream repository is [Marloweeee/RS_GRPO_OPD](https://github.com/Marloweeee/RS_GRPO_OPD/tree/00cf93e9486ea9c0b491ac8f2f6b08a978e704f8). The source snapshot uses commit `00cf93e9486ea9c0b491ac8f2f6b08a978e704f8` and the Git tree `0e63418cf41616735c434a387d242ed984677b5a` for its original `swift/` directory. The [upstream license](LICENSE) and [framework requirements](requirements/framework.txt) accompany this copy.

All 505 original Swift files retain their original paths and contents. Two additional source files integrate the V1.7 training path.

- [swift/trainers/georod.py](swift/trainers/georod.py) connects Swift to the optimizer-step lifecycle.
- [swift/rlhf_trainers/georod_trainer.py](swift/rlhf_trainers/georod_trainer.py) implements the grouped GeoRoD update.

The `georod/` package implements the V1.7 method, training pipeline and evaluation. The three [annotation converters](tools/data/README.md) adapt the upstream preprocessing code to local paths, validated inputs and new output files. Standalone visualization, benchmark and ablation projects outside the upstream Swift tree are excluded.

The original datasets and pretrained model files have their own terms. This checkout contains only synthetic examples. No original training checkpoints, production logs or test-set predictions are included.
