#!/bin/bash

rm -rf logs/*
python finetune.py --config configs/train_no_br_config.json --mode retrain
python finetune.py --config configs/train_add_100_br_config.json --mode both
python finetune.py --config configs/train_add_500_br_config.json --mode both
python finetune.py --config configs/train_add_1000_br_config.json --mode both
python finetune.py --config configs/train_add_5000_br_config.json --mode both
python finetune.py --config configs/train_add_8000_br_config.json --mode both