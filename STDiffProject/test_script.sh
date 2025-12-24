# Get the absolute path of the script directory automatically
# If it does not work, specify ProjDir manually
ProjDir="$( cd "$( dirname "${BASH_SOURCE[0]}" )" >/dev/null 2>&1 && pwd )"
echo "Project directory: $ProjDir"

# accelerate launch --config_file $ProjDir/stdiff/configs/accelerate_config.yaml --main_process_port 29520 --num_processes 4 $ProjDir/stdiff/test_stdiff.py --test_config ./configs/kth_test_config.yaml
accelerate launch --config_file $ProjDir/stdiff/configs/accelerate_config.yaml --main_process_port 29520 --num_processes 4 $ProjDir/stdiff/test_stdiff.py --test_config ./configs/brain_test_config.yaml