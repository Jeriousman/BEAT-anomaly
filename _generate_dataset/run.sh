python 1_filter.py --input_folder 20250829_weekenddata_right --filter_strictness 1.5
python 2_augmentation.py --input_folder 20250829_weekenddata_right --aug 10
python 3_generate_anomaly_and_mask.py --input_folder 20250829_weekenddata_right --num 10
python 4_generate_annotation.py --input_folder 20250829_weekenddata_right
python 5_generate_1cls.py --input_folder 20250829_weekenddata_right
python 6_generate_final_folder.py --input_folder 20250829_weekenddata_right
