#!/usr/bin/env python
import argparse

from src.trainer import TelecomAntiFraudTrainer
from src.utils import set_seed

if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--config', type=str, default='configs/default.yaml')
    args = parser.parse_args()
    set_seed()
    trainer = TelecomAntiFraudTrainer(args.config)
    trainer.train()
    print('Training complete. Model saved.')
