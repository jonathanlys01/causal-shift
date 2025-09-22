#!/bin/bash

set -x


start_time=$(date +%s)

PATH_TO_MODEL="small_experiments/gpt2-gated/final_model.pt"
TYPE_OF_MODEL="gated"
COMMON_ARGS="--batch_size 32 --n_batches 100"

python eval.py --model_path $PATH_TO_MODEL --type $TYPE_OF_MODEL $COMMON_ARGS --dataset_name "HuggingFaceFW/fineweb"
python eval.py --model_path $PATH_TO_MODEL --type $TYPE_OF_MODEL $COMMON_ARGS --dataset_name "Salesforce/wikitext" --config_name wikitext-103-raw-v1
python eval.py --model_path $PATH_TO_MODEL --type $TYPE_OF_MODEL $COMMON_ARGS --dataset_name "cimec/lambada"
python eval.py --model_path $PATH_TO_MODEL --type $TYPE_OF_MODEL $COMMON_ARGS --dataset_name "Skylion007/openwebtext"



# time taken
end_time=$(date +%s)
duration=$((end_time - start_time))
echo "Total time taken: $((duration / 60)) minutes and $((duration % 60)) seconds"


# python eval.py --model_path path --dataset_name "HuggingFaceFW/fineweb"
# python eval.py --model_path path --dataset_name "Salesforce/wikitext" --config_name wikitext-103-raw-v1
# python eval.py --model_path path --dataset_name "cimec/lambada"
# python eval.py --model_path path --dataset_name "Skylion007/openwebtext"
