@echo off
chcp 65001 > nul

echo 开始训练情商聊天助手...

python train_lora.py ^
    --model_name_or_path ./chatglm3-6b ^
    --data_path ./data/emotion_chat_data.json ^
    --output_dir ./output ^
    --overwrite_output_dir ^
    --num_train_epochs 3 ^
    --per_device_train_batch_size 4 ^
    --per_device_eval_batch_size 4 ^
    --gradient_accumulation_steps 4 ^
    --learning_rate 2e-4 ^
    --weight_decay 0.01 ^
    --lr_scheduler_type cosine ^
    --warmup_steps 100 ^
    --logging_steps 10 ^
    --save_steps 500 ^
    --eval_steps 500 ^
    --evaluation_strategy steps ^
    --save_strategy steps ^
    --save_total_limit 3 ^
    --load_best_model_at_end ^
    --metric_for_best_model eval_loss ^
    --greater_is_better False ^
    --fp16 ^
    --dataloader_num_workers 4 ^
    --remove_unused_columns False ^
    --seed 42 ^
    --lora_r 8 ^
    --lora_alpha 32 ^
    --lora_dropout 0.1

if %ERRORLEVEL% NEQ 0 (
    echo 训练过程中出现错误！
    pause
    exit /b %ERRORLEVEL%
)

echo 训练完成！
echo 开始推理测试...

python inference.py ^
    --base_model_path ./chatglm3-6b ^
    --lora_model_path ./output ^
    --mode batch ^
    --test_data_path ./data/emotion_chat_data.json ^
    --output_path ./test_results.json

echo 所有任务完成！
pause
