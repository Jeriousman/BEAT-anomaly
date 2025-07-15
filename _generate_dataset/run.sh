python 1_filter.py --input_folder left --filter_strictness 1.5
python 2_augmentation.py --input_folder left --aug 10
python 3_generate_anomaly_and_mask.py --input_folder left --num 10
python 4_generate_annotation.py --input_folder left
python 5_generate_1cls.py --input_folder left
python 6_generate_final_folder.py --input_folder left
