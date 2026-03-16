# SVHN TGIP Pruning Summary

This run first trains a stronger SVHN teacher with longer training, optional augmentation, label smoothing, and a teacher learning-rate schedule.
A distill-only control reuses the full unpruned architecture and applies the same post-hoc distillation-style fine-tuning budget without removing neurons.
Global normalized unique-TGIP scores every hidden neuron, normalizes scores within each layer, pools candidates globally, prioritizes locked gates, and prunes the globally weakest neurons subject to minimum-width constraints.
The final hidden layer is pruned too; when it has no downstream hidden targets, semantic targets come from labels by default or teacher top-1 logits if requested.
Pruning stops using validation accuracy and validation routing-spine gate-kNN, not test metrics.

## Teacher

- Teacher train accuracy: 1.0000
- Teacher validation accuracy: 0.8458
- Teacher test accuracy: 0.8227
- Teacher validation spine gate-kNN: 0.8449
- Teacher test spine gate-kNN: 0.8239

## Controls And Pruning

- Control rounds completed: 50
- Prune rounds completed: 50
- Best validation stage: `teacher`
- Best routing stage: `teacher`
- Best control stage: `control_round_03`
- Smallest pruned stage within thresholds: `round_50`
- Stop reason: `completed configured rounds`

## Rate-Distortion

Rate-distortion outputs report test error, test accuracy, and gate-kNN against fraction pruned. The teacher sits at fraction pruned 0. Control rounds also stay at 0, isolating gains from extra distillation alone.

## Prune Table

| stage | widths | frac pruned | val acc | val spine | test acc | test spine |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| round_01 | 1024x463x1019x1008x1010x1021 | 0.097 | 0.8297 | 0.8350 | 0.8070 | 0.8126 |
| round_02 | 1024x442x938x889x755x958 | 0.185 | 0.8287 | 0.8345 | 0.8084 | 0.8178 |
| round_03 | 1024x420x858x772x705x742 | 0.264 | 0.8305 | 0.8341 | 0.7975 | 0.8089 |
| round_04 | 1024x320x736x680x589x735 | 0.335 | 0.8285 | 0.8318 | 0.8039 | 0.8109 |
| round_05 | 963x298x640x624x543x623 | 0.399 | 0.8290 | 0.8348 | 0.7987 | 0.8090 |
| round_06 | 880x271x577x556x487x566 | 0.457 | 0.8275 | 0.8320 | 0.8027 | 0.8098 |
| round_07 | 804x238x523x495x440x519 | 0.509 | 0.8225 | 0.8269 | 0.7980 | 0.8074 |
| round_08 | 730x215x476x446x391x475 | 0.555 | 0.8241 | 0.8284 | 0.7998 | 0.8102 |
| round_09 | 664x196x432x404x343x436 | 0.597 | 0.8198 | 0.8279 | 0.7874 | 0.8037 |
| round_10 | 601x179x392x361x302x408 | 0.635 | 0.8205 | 0.8258 | 0.7889 | 0.8035 |
| round_11 | 547x165x355x318x270x379 | 0.669 | 0.8216 | 0.8266 | 0.7942 | 0.8052 |
| round_12 | 500x150x323x286x239x348 | 0.700 | 0.8236 | 0.8274 | 0.7956 | 0.8058 |
| round_13 | 456x134x296x259x212x320 | 0.727 | 0.8198 | 0.8263 | 0.7872 | 0.8019 |
| round_14 | 413x120x271x234x190x297 | 0.752 | 0.8193 | 0.8255 | 0.7848 | 0.8013 |
| round_15 | 376x109x244x209x174x276 | 0.774 | 0.8180 | 0.8245 | 0.7836 | 0.8026 |
| round_16 | 340x97x220x186x160x262 | 0.794 | 0.8208 | 0.8269 | 0.7904 | 0.8020 |
| round_17 | 303x87x205x172x146x241 | 0.812 | 0.8214 | 0.8289 | 0.7954 | 0.8049 |
| round_18 | 277x77x186x158x133x223 | 0.828 | 0.8213 | 0.8231 | 0.7954 | 0.8062 |
| round_19 | 258x72x172x144x116x202 | 0.843 | 0.8201 | 0.8274 | 0.7930 | 0.8042 |
| round_20 | 237x69x151x133x105x188 | 0.856 | 0.8182 | 0.8237 | 0.7944 | 0.8058 |
| round_21 | 215x65x140x119x97x174 | 0.868 | 0.8165 | 0.8237 | 0.7857 | 0.7992 |
| round_22 | 197x60x131x110x88x158 | 0.879 | 0.8205 | 0.8249 | 0.7894 | 0.8017 |
| round_23 | 177x59x121x100x81x147 | 0.889 | 0.8195 | 0.8226 | 0.7910 | 0.8021 |
| round_24 | 164x51x111x90x76x140 | 0.897 | 0.8187 | 0.8252 | 0.7908 | 0.8014 |
| round_25 | 152x47x102x84x69x130 | 0.905 | 0.8182 | 0.8206 | 0.7874 | 0.7984 |
| round_26 | 141x43x96x77x66x118 | 0.912 | 0.8171 | 0.8231 | 0.7887 | 0.8002 |
| round_27 | 127x39x92x72x63x109 | 0.918 | 0.8104 | 0.8175 | 0.7784 | 0.7953 |
| round_28 | 115x35x86x67x60x104 | 0.924 | 0.8116 | 0.8180 | 0.7842 | 0.7957 |
| round_29 | 106x32x80x62x56x100 | 0.929 | 0.8097 | 0.8202 | 0.7825 | 0.7979 |
| round_30 | 98x29x73x57x54x97 | 0.934 | 0.8087 | 0.8159 | 0.7850 | 0.7936 |
| round_31 | 91x28x69x53x50x92 | 0.938 | 0.8090 | 0.8129 | 0.7782 | 0.7925 |
| round_32 | 85x25x65x50x46x89 | 0.941 | 0.8017 | 0.8108 | 0.7754 | 0.7852 |
| round_33 | 79x25x60x46x43x86 | 0.945 | 0.8044 | 0.8112 | 0.7764 | 0.7865 |
| round_34 | 72x25x57x44x41x82 | 0.948 | 0.8066 | 0.8123 | 0.7823 | 0.7873 |
| round_35 | 67x25x54x41x39x78 | 0.951 | 0.8043 | 0.8103 | 0.7740 | 0.7855 |
| round_36 | 64x25x52x39x38x71 | 0.953 | 0.8056 | 0.8129 | 0.7725 | 0.7884 |
| round_37 | 60x25x51x37x37x66 | 0.955 | 0.8041 | 0.8053 | 0.7737 | 0.7817 |
| round_38 | 56x25x48x35x35x65 | 0.957 | 0.7978 | 0.8027 | 0.7671 | 0.7815 |
| round_39 | 52x25x45x33x34x64 | 0.959 | 0.7979 | 0.8018 | 0.7667 | 0.7800 |
| round_40 | 47x25x45x32x33x61 | 0.960 | 0.7940 | 0.7959 | 0.7692 | 0.7765 |
| round_41 | 44x25x44x30x33x58 | 0.962 | 0.7880 | 0.7922 | 0.7618 | 0.7714 |
| round_42 | 41x25x42x29x31x58 | 0.963 | 0.7919 | 0.7915 | 0.7621 | 0.7702 |
| round_43 | 38x25x42x28x28x58 | 0.964 | 0.7876 | 0.7887 | 0.7641 | 0.7662 |
| round_44 | 36x25x40x27x28x57 | 0.965 | 0.7856 | 0.7846 | 0.7657 | 0.7668 |
| round_45 | 36x25x39x25x27x55 | 0.966 | 0.7857 | 0.7867 | 0.7643 | 0.7690 |
| round_46 | 35x25x38x25x27x52 | 0.967 | 0.7884 | 0.7896 | 0.7644 | 0.7665 |
| round_47 | 34x25x36x25x27x50 | 0.968 | 0.7870 | 0.7870 | 0.7565 | 0.7627 |
| round_48 | 33x25x35x25x27x48 | 0.969 | 0.7886 | 0.7870 | 0.7598 | 0.7622 |
| round_49 | 31x25x34x25x27x47 | 0.969 | 0.7850 | 0.7796 | 0.7561 | 0.7596 |
| round_50 | 29x25x34x25x27x46 | 0.970 | 0.7800 | 0.7799 | 0.7529 | 0.7565 |

## Configuration

```json
{
  "data_root": "data",
  "output_dir": "runs/svhn_tgip",
  "seed": 42,
  "device": "cuda",
  "hidden_dim": 1024,
  "depth": 6,
  "batch_size": 256,
  "eval_batch_size": 512,
  "analysis_batch_size": 512,
  "num_workers": 2,
  "analysis_size": 12000,
  "bank_size": 20000,
  "knn_k": 15,
  "knn_chunk_size": 1024,
  "mi_chunk_size": 256,
  "val_train_size": 45000,
  "epochs": null,
  "lr": null,
  "weight_decay": null,
  "teacher_epochs": 40,
  "teacher_lr": 0.001,
  "teacher_weight_decay": 0.0005,
  "teacher_label_smoothing": 0.05,
  "teacher_scheduler": "cosine",
  "teacher_step_size": 15,
  "teacher_gamma": 0.3,
  "teacher_extra_finetune_epochs": 3,
  "augment": false,
  "finetune_epochs": 3,
  "finetune_lr": 0.0005,
  "lambda_kl": 1.0,
  "lambda_gate": 0.5,
  "prune_rounds": 50,
  "control_rounds": 50,
  "global_prune_fraction": 0.1,
  "max_remove_per_layer": null,
  "min_width": 25,
  "entropy_threshold": 0.1,
  "lambda_red": 0.25,
  "target_mode": "last2",
  "final_target_mode": "labels",
  "redundancy_mode": "mi",
  "max_val_acc_drop": 0.1,
  "max_val_gateknn_drop": 0.1,
  "patience_rounds": 1,
  "save_every_round": false
}
```
