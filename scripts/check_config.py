#!/usr/bin/env python3
from __future__ import annotations
import argparse, json
from hybrid_bp_nsg.config import load_config
from hybrid_bp_nsg.code import build_code
ap=argparse.ArgumentParser(); ap.add_argument('config')
args=ap.parse_args()
cfg=load_config(args.config)
code=build_code(cfg)
print(json.dumps({
  'config': args.config,
  'output_dir': cfg['project']['output_dir'],
  'target_basis': cfg['rescue'].get('target_basis'),
  'max_expanded_weight': cfg['rescue'].get('max_expanded_weight'),
  'filter_by_target_weight': cfg['data'].get('filter_by_target_weight'),
  'require_candidate_positive': cfg['data'].get('require_candidate_positive'),
  'candidate_bank_inject_oracle_positive': cfg['rescue'].get('candidate_bank_inject_oracle_positive'),
  'pattern_test_engine': cfg['rescue'].get('pattern_test_engine'),
  'early_accept_crc_valid': cfg['rescue'].get('early_accept_crc_valid'),
  'eval_profile_snr_db_grid': cfg.get('eval', {}).get('profile_snr_db_grid'),
  'eval_target_frame_errors': cfg.get('eval', {}).get('target_frame_errors'),
  'eval_max_samples_per_point': cfg.get('eval', {}).get('max_samples_per_point'),
  'eval_min_samples_per_point': cfg.get('eval', {}).get('min_samples_per_point'),
  'eval_adaptive_stop_decoder': cfg.get('eval', {}).get('adaptive_stop_decoder'),
  'eval_checkpoint_every_samples': cfg.get('eval', {}).get('checkpoint_every_samples'),
  'data_profile_snr_db_grid': cfg.get('data', {}).get('profile_snr_db_grid'),
  'data_stratified_generation': cfg.get('data', {}).get('stratified_generation'),
  'data_stratified_profile_fracs': cfg.get('data', {}).get('stratified_profile_fracs'),
  'train_loss_weights': cfg.get('train', {}).get('loss_weights'),
  'train_warmup_epochs': cfg.get('train', {}).get('warmup_epochs'),
  'cdl_c_resource_mapping': cfg.get('channel', {}).get('cdl_c', {}).get('resource_mapping'),
  'cdl_c_cyclic_prefix_length': cfg.get('channel', {}).get('cdl_c', {}).get('cyclic_prefix_length'),
  'cdl_c_strict_sionna': cfg.get('channel', {}).get('cdl_c', {}).get('strict_sionna'),
  'code': code.code_summary(),
}, indent=2, default=str))
