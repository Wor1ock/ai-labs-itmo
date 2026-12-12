# Laboratory work 5: LoRA fine-tuning of a dialog model

Goal: teach one decoder-only LLM to answer in dialogs. Use LoRA or QLoRA. Compare the new model with the original model.

## Task

1. Select a model on Hugging Face. The limit is 8B parameters. Select a dataset with dialog-history to next-reply pairs. Give a short reason for both choices.
2. Prepare the train, validation and test splits. Use the chat template. Compute the loss on the assistant answer tokens only.
3. Test the original model in zero-shot mode on 3-5 requests that are close to the dataset.
4. Compute BLEU-4 and METEOR on at least 100 test examples. Use deterministic generation. Use only the assistant answer as prediction and as reference.
5. Fine-tune the model with LoRA or QLoRA. Report the hyperparameters, the number of trainable parameters, the training time and the peak VRAM.
6. Test the new model on the same 3-5 requests. Compare the answers with the zero-shot answers.
7. Recompute the metrics with the same protocol, the same examples and the same generation parameters.
8. Compare the metrics and the examples before and after training. Write the conclusions. Name the limits of BLEU and METEOR for this task.

## Compute guidelines

| Resource or parameter | Recommended mode |
| --- | --- |
| Colab T4, about 16 GB | 0.5-1.5B with LoRA in FP16, or 3-7B with QLoRA |
| GPU 24 GB | up to 3B with LoRA, or 7-8B with QLoRA |
| Sequence length | start with 512-1024 tokens |
| Micro-batch | 1-2 |
| Effective batch | about 8-16 |
| LoRA rank | start with 8 or 16 |
| Training | usually 100-300 optimizer steps or one small epoch |
| Memory saving | 4-bit base, gradient checkpointing, 8-bit optimizer |
