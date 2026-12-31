# GPT-2-Medium LoRA experts

[All results](../../README.md#results) · [Training commands](../../experiments/run30/README.md) · [Evaluation protocol](../benchmark.md)

We study continual learning from data that can include user interactions during inference. These experiments use self-generated replay (dreams) as a controlled test.

The tables report full-window cross-entropy (CE) in nats per token on 4,203 independent windows. Each dataset has equal weight. Δ CE is the change from the pretrained model and Δ % divides that change by baseline CE and multiplies by 100. Lower is better. The daily curves use the training archive’s validation windows. Their endpoint values can differ from the independent scores.

## Adapter capacity and routing

A single rank-20 LoRA and five rank-4 LoRAs each train 1,025,620 parameters on the frozen model’s output head. At day 38, the single adapter achieved **3.3236** mean CE across eight sets. The five rank-4 adapters reached **3.3803** with centroid routing, but kept general-set CE closer to baseline.

![Daily validation for the single adapter and three expert pools through day 38](../figures/medium-experts.svg)

The training stream assigns real examples to their domain adapter. At evaluation, the router observes 16 tokens, with the frozen model scoring the first 15 predictions. The adaptive rank-16 runs mix the next-token probabilities of the top two experts. The per-checkpoint tables include alternative routes. The known-domain control uses labels available only for the five trained domains.

## Independent benchmark

![GPT-2-Medium adapter configurations by dataset](../tables/medium-experts.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | GPT-2-Medium<br>Base CE | GPT-2-Medium<br>single r20 | GPT-2-Medium<br>five r4 | GPT-2-Medium<br>r16 traffic | GPT-2-Medium<br>r16 uniform | GPT-2-Medium<br>r16 50/50 | GPT-2-Medium<br>six r16 day 38 | GPT-2-Medium<br>six r16 day 73 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 2.2876 | 1.8516<br>−0.4360 (−19.0580%) | 2.2156<br>−0.0720 (−3.1495%) | 1.9282<br>−0.3594 (−15.7122%) | 1.9879<br>−0.2997 (−13.1008%) | 1.9416<br>−0.3460 (−15.1265%) | 1.9488<br>−0.3388 (−14.8104%) | 1.9758<br>−0.3118 (−13.6312%) |
| German | 3.9699 | 3.7360<br>−0.2339 (−5.8921%) | 3.9290<br>−0.0409 (−1.0303%) | 3.8006<br>−0.1693 (−4.2658%) | 3.8141<br>−0.1558 (−3.9253%) | 3.8019<br>−0.1681 (−4.2331%) | 3.8025<br>−0.1674 (−4.2165%) | 3.7853<br>−0.1847 (−4.6513%) |
| Dutch | 4.4896 | 4.3126<br>−0.1770 (−3.9415%) | 4.3378<br>−0.1517 (−3.3793%) | 4.1782<br>−0.3113 (−6.9348%) | 4.1720<br>−0.3176 (−7.0741%) | 4.1877<br>−0.3019 (−6.7238%) | 4.1896<br>−0.2999 (−6.6810%) | 4.1726<br>−0.3170 (−7.0607%) |
| PubMed | 2.8254 | 2.8391<br>+0.0137 (+0.4864%) | 2.8190<br>−0.0064 (−0.2252%) | 2.8223<br>−0.0031 (−0.1096%) | 2.8192<br>−0.0062 (−0.2210%) | 2.8225<br>−0.0029 (−0.1021%) | 2.8255<br>+0.0001 (+0.0027%) | 2.8433<br>+0.0179 (+0.6331%) |
| French | 3.8401 | 3.7369<br>−0.1032 (−2.6886%) | 3.7648<br>−0.0753 (−1.9621%) | 3.7169<br>−0.1232 (−3.2088%) | 3.7172<br>−0.1229 (−3.2016%) | 3.7272<br>−0.1129 (−2.9407%) | 3.7304<br>−0.1097 (−2.8569%) | 3.7466<br>−0.0935 (−2.4360%) |
| Web | 3.4696 | 3.5752<br>+0.1056 (+3.0438%) | 3.4780<br>+0.0083 (+0.2402%) | 3.5541<br>+0.0845 (+2.4350%) | 3.4954<br>+0.0258 (+0.7435%) | 3.5080<br>+0.0384 (+1.1070%) | 3.5214<br>+0.0518 (+1.4922%) | 3.5786<br>+0.1090 (+3.1410%) |
| C4 | 3.4203 | 3.4795<br>+0.0591 (+1.7290%) | 3.4242<br>+0.0039 (+0.1140%) | 3.4721<br>+0.0518 (+1.5134%) | 3.4347<br>+0.0144 (+0.4207%) | 3.4440<br>+0.0237 (+0.6934%) | 3.4793<br>+0.0589 (+1.7232%) | 3.5587<br>+0.1384 (+4.0463%) |
| Pile | 3.0800 | 3.0576<br>−0.0223 (−0.7248%) | 3.0737<br>−0.0063 (−0.2044%) | 3.0658<br>−0.0142 (−0.4606%) | 3.0429<br>−0.0371 (−1.2041%) | 3.0382<br>−0.0418 (−1.3559%) | 3.0614<br>−0.0186 (−0.6028%) | 3.1307<br>+0.0508 (+1.6490%) |
| **Five trained domains** | 3.4825 | 3.2953<br>−0.1873 (−5.3774%) | 3.4133<br>−0.0693 (−1.9892%) | 3.2892<br>−0.1933 (−5.5502%) | 3.3021<br>−0.1805 (−5.1819%) | 3.2962<br>−0.1864 (−5.3511%) | 3.2994<br>−0.1832 (−5.2593%) | 3.3047<br>−0.1778 (−5.1063%) |
| **Three general sets** | 3.3233 | 3.3708<br>+0.0475 (+1.4285%) | 3.3253<br>+0.0020 (+0.0595%) | 3.3640<br>+0.0407 (+1.2243%) | 3.3243<br>+0.0010 (+0.0311%) | 3.3301<br>+0.0068 (+0.2042%) | 3.3540<br>+0.0307 (+0.9243%) | 3.4227<br>+0.0994 (+2.9907%) |
| **All eight sets** | 3.4228 | 3.3236<br>−0.0992 (−2.8994%) | 3.3803<br>−0.0426 (−1.2433%) | 3.3173<br>−0.1055 (−3.0836%) | 3.3104<br>−0.1124 (−3.2839%) | 3.3089<br>−0.1139 (−3.3284%) | 3.3199<br>−0.1030 (−3.0079%) | 3.3489<br>−0.0739 (−2.1582%) |

</details>

## Dream allocation

Each day has 2,048 dream windows. The traffic policy follows router usage with a minimum allocation per domain. The uniform policy splits the budget equally. The 50/50 policy assigns half uniformly and half by traffic.

![Daily validation for traffic, uniform and 50/50 quotas](../figures/medium-quotas.svg)

With five rank-16 adapters, traffic quotas gave the lowest trained-domain CE (**3.2892**). Uniform quotas gave the lowest general-set CE (**3.3243**). The 50/50 split gave the lowest all-set mean (**3.3089**) in this comparison.

### Six rank-16 adapters

The frozen base generates 171 dreams per day for a dedicated sixth adapter. The router can select any of the six adapters. The dashed line marks day 38.

![Daily dream windows by teacher from day 1 through day 73](../figures/medium-six-budget.svg)

General-set CE rose from **3.3540** on day 38 to **3.4227** on day 73. Trained-domain CE changed from **3.2994** to **3.3047** over the same period.

## Per-checkpoint scores

The first five configurations were scored on day 38. A dash indicates that the dataset has no assigned domain expert.

### Single rank-20 LoRA

![GPT-2-Medium CE by dataset for single rank-20 LoRA](../tables/medium-single-r20.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Trained CE | Δ CE | Δ % |
| --- | ---: | ---: | ---: | ---: |
| Python | 2.2876 | 1.8516 | −0.4360 | −19.0580% |
| German | 3.9699 | 3.7360 | −0.2339 | −5.8921% |
| Dutch | 4.4896 | 4.3126 | −0.1770 | −3.9415% |
| PubMed | 2.8254 | 2.8391 | +0.0137 | +0.4864% |
| French | 3.8401 | 3.7369 | −0.1032 | −2.6886% |
| Web | 3.4696 | 3.5752 | +0.1056 | +3.0438% |
| C4 | 3.4203 | 3.4795 | +0.0591 | +1.7290% |
| Pile | 3.0800 | 3.0576 | −0.0223 | −0.7248% |
| **Five trained domains** | 3.4825 | 3.2953 | −0.1873 | −5.3774% |
| **Three general sets** | 3.3233 | 3.3708 | +0.0475 | +1.4285% |
| **All eight sets** | 3.4228 | 3.3236 | −0.0992 | −2.8994% |

</details>

### Five rank-4 LoRAs

![GPT-2-Medium CE by dataset for five rank-4 LoRAs](../tables/medium-five-r4.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Centroid CE | Δ CE | Δ % | Known domain |
| --- | ---: | ---: | ---: | ---: | ---: |
| Python | 2.2876 | 2.2156 | −0.0720 | −3.1495% | 1.8364<br>−0.4512 (−19.7222%) |
| German | 3.9699 | 3.9290 | −0.0409 | −1.0303% | 3.8010<br>−0.1690 (−4.2561%) |
| Dutch | 4.4896 | 4.3378 | −0.1517 | −3.3793% | 4.2548<br>−0.2348 (−5.2289%) |
| PubMed | 2.8254 | 2.8190 | −0.0064 | −0.2252% | 2.8089<br>−0.0165 (−0.5839%) |
| French | 3.8401 | 3.7648 | −0.0753 | −1.9621% | 3.7532<br>−0.0869 (−2.2638%) |
| Web | 3.4696 | 3.4780 | +0.0083 | +0.2402% | — |
| C4 | 3.4203 | 3.4242 | +0.0039 | +0.1140% | — |
| Pile | 3.0800 | 3.0737 | −0.0063 | −0.2044% | — |
| **Five trained domains** | 3.4825 | 3.4133 | −0.0693 | −1.9892% | 3.2909<br>−0.1917 (−5.5036%) |
| **Three general sets** | 3.3233 | 3.3253 | +0.0020 | +0.0595% | — |
| **All eight sets** | 3.4228 | 3.3803 | −0.0426 | −1.2433% | — |

</details>

### Five rank-16 LoRAs, traffic quotas

![GPT-2-Medium CE by dataset for five rank-16 LoRAs, traffic quotas](../tables/medium-r16-traffic.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Top-2 CE | Δ CE | Δ % | Top-3 | Top-1 | Known domain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 2.2876 | 1.9282 | −0.3594 | −15.7122% | 1.9252<br>−0.3624 (−15.8421%) | 1.9920<br>−0.2956 (−12.9220%) | 1.8459<br>−0.4417 (−19.3077%) |
| German | 3.9699 | 3.8006 | −0.1693 | −4.2658% | 3.7955<br>−0.1744 (−4.3934%) | 3.8359<br>−0.1340 (−3.3765%) | 3.7475<br>−0.2224 (−5.6016%) |
| Dutch | 4.4896 | 4.1782 | −0.3113 | −6.9348% | 4.1763<br>−0.3133 (−6.9782%) | 4.1953<br>−0.2942 (−6.5539%) | 4.1255<br>−0.3640 (−8.1080%) |
| PubMed | 2.8254 | 2.8223 | −0.0031 | −0.1096% | 2.8208<br>−0.0046 (−0.1635%) | 2.8272<br>+0.0018 (+0.0639%) | 2.8096<br>−0.0158 (−0.5601%) |
| French | 3.8401 | 3.7169 | −0.1232 | −3.2088% | 3.7114<br>−0.1287 (−3.3517%) | 3.7536<br>−0.0866 (−2.2543%) | 3.7200<br>−0.1202 (−3.1292%) |
| Web | 3.4696 | 3.5541 | +0.0845 | +2.4350% | 3.5468<br>+0.0772 (+2.2253%) | 3.5830<br>+0.1134 (+3.2681%) | — |
| C4 | 3.4203 | 3.4721 | +0.0518 | +1.5134% | 3.4666<br>+0.0463 (+1.3523%) | 3.4904<br>+0.0701 (+2.0494%) | — |
| Pile | 3.0800 | 3.0658 | −0.0142 | −0.4606% | 3.0576<br>−0.0223 (−0.7248%) | 3.1028<br>+0.0228 (+0.7415%) | — |
| **Five trained domains** | 3.4825 | 3.2892 | −0.1933 | −5.5502% | 3.2858<br>−0.1967 (−5.6479%) | 3.3208<br>−0.1617 (−4.6441%) | 3.2497<br>−0.2328 (−6.6852%) |
| **Three general sets** | 3.3233 | 3.3640 | +0.0407 | +1.2243% | 3.3570<br>+0.0337 (+1.0144%) | 3.3921<br>+0.0688 (+2.0695%) | — |
| **All eight sets** | 3.4228 | 3.3173 | −0.1055 | −3.0836% | 3.3125<br>−0.1103 (−3.2221%) | 3.3475<br>−0.0753 (−2.1997%) | — |

</details>

### Five rank-16 LoRAs, uniform quotas

![GPT-2-Medium CE by dataset for five rank-16 LoRAs, uniform quotas](../tables/medium-r16-uniform.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Top-2 CE | Δ CE | Δ % | Top-3 | Top-1 | Known domain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 2.2876 | 1.9879 | −0.2997 | −13.1008% | 1.9602<br>−0.3275 (−14.3142%) | 2.0197<br>−0.2679 (−11.7108%) | 1.8694<br>−0.4182 (−18.2815%) |
| German | 3.9699 | 3.8141 | −0.1558 | −3.9253% | 3.8050<br>−0.1649 (−4.1534%) | 3.8495<br>−0.1204 (−3.0337%) | 3.7537<br>−0.2162 (−5.4462%) |
| Dutch | 4.4896 | 4.1720 | −0.3176 | −7.0741% | 4.1681<br>−0.3214 (−7.1593%) | 4.1901<br>−0.2995 (−6.6710%) | 4.1135<br>−0.3760 (−8.3755%) |
| PubMed | 2.8254 | 2.8192 | −0.0062 | −0.2210% | 2.8179<br>−0.0075 (−0.2640%) | 2.8253<br>−0.0001 (−0.0018%) | 2.8125<br>−0.0129 (−0.4573%) |
| French | 3.8401 | 3.7172 | −0.1229 | −3.2016% | 3.7134<br>−0.1268 (−3.3010%) | 3.7344<br>−0.1057 (−2.7530%) | 3.7141<br>−0.1260 (−3.2810%) |
| Web | 3.4696 | 3.4954 | +0.0258 | +0.7435% | 3.4919<br>+0.0223 (+0.6424%) | 3.5125<br>+0.0428 (+1.2342%) | — |
| C4 | 3.4203 | 3.4347 | +0.0144 | +0.4207% | 3.4326<br>+0.0123 (+0.3594%) | 3.4471<br>+0.0268 (+0.7825%) | — |
| Pile | 3.0800 | 3.0429 | −0.0371 | −1.2041% | 3.0329<br>−0.0471 (−1.5289%) | 3.0629<br>−0.0171 (−0.5537%) | — |
| **Five trained domains** | 3.4825 | 3.3021 | −0.1805 | −5.1819% | 3.2929<br>−0.1896 (−5.4442%) | 3.3238<br>−0.1587 (−4.5576%) | 3.2527<br>−0.2299 (−6.6007%) |
| **Three general sets** | 3.3233 | 3.3243 | +0.0010 | +0.0311% | 3.3191<br>−0.0042 (−0.1254%) | 3.3408<br>+0.0175 (+0.5269%) | — |
| **All eight sets** | 3.4228 | 3.3104 | −0.1124 | −3.2839% | 3.3028<br>−0.1201 (−3.5077%) | 3.3302<br>−0.0926 (−2.7064%) | — |

</details>

### Five rank-16 LoRAs, 50/50 quotas

![GPT-2-Medium CE by dataset for five rank-16 LoRAs, 50/50 quotas](../tables/medium-r16-half.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Top-2 CE | Δ CE | Δ % | Top-3 | Top-1 | Known domain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 2.2876 | 1.9416 | −0.3460 | −15.1265% | 1.9273<br>−0.3603 (−15.7495%) | 1.9957<br>−0.2920 (−12.7626%) | 1.8478<br>−0.4398 (−19.2259%) |
| German | 3.9699 | 3.8019 | −0.1681 | −4.2331% | 3.7964<br>−0.1735 (−4.3712%) | 3.8334<br>−0.1365 (−3.4385%) | 3.7473<br>−0.2226 (−5.6074%) |
| Dutch | 4.4896 | 4.1877 | −0.3019 | −6.7238% | 4.1848<br>−0.3047 (−6.7875%) | 4.2032<br>−0.2863 (−6.3781%) | 4.1342<br>−0.3554 (−7.9160%) |
| PubMed | 2.8254 | 2.8225 | −0.0029 | −0.1021% | 2.8209<br>−0.0045 (−0.1603%) | 2.8278<br>+0.0024 (+0.0846%) | 2.8150<br>−0.0104 (−0.3697%) |
| French | 3.8401 | 3.7272 | −0.1129 | −2.9407% | 3.7219<br>−0.1183 (−3.0794%) | 3.7537<br>−0.0865 (−2.2516%) | 3.7284<br>−0.1118 (−2.9106%) |
| Web | 3.4696 | 3.5080 | +0.0384 | +1.1070% | 3.5040<br>+0.0344 (+0.9916%) | 3.5251<br>+0.0555 (+1.5995%) | — |
| C4 | 3.4203 | 3.4440 | +0.0237 | +0.6934% | 3.4408<br>+0.0205 (+0.5989%) | 3.4566<br>+0.0363 (+1.0600%) | — |
| Pile | 3.0800 | 3.0382 | −0.0418 | −1.3559% | 3.0325<br>−0.0474 (−1.5401%) | 3.0684<br>−0.0116 (−0.3764%) | — |
| **Five trained domains** | 3.4825 | 3.2962 | −0.1864 | −5.3511% | 3.2903<br>−0.1923 (−5.5209%) | 3.3227<br>−0.1598 (−4.5880%) | 3.2545<br>−0.2280 (−6.5472%) |
| **Three general sets** | 3.3233 | 3.3301 | +0.0068 | +0.2042% | 3.3258<br>+0.0025 (+0.0748%) | 3.3500<br>+0.0267 (+0.8040%) | — |
| **All eight sets** | 3.4228 | 3.3089 | −0.1139 | −3.3284% | 3.3036<br>−0.1192 (−3.4835%) | 3.3330<br>−0.0898 (−2.6248%) | — |

</details>

### Six rank-16 LoRAs, day 38

![GPT-2-Medium CE by dataset for six rank-16 LoRAs, day 38](../tables/medium-six-38.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Top-2 CE | Δ CE | Δ % | Top-3 | Top-1 | Known domain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 2.2876 | 1.9488 | −0.3388 | −14.8104% | 1.9243<br>−0.3633 (−15.8812%) | 1.9924<br>−0.2952 (−12.9029%) | 1.8458<br>−0.4418 (−19.3136%) |
| German | 3.9699 | 3.8025 | −0.1674 | −4.2165% | 3.7958<br>−0.1741 (−4.3847%) | 3.8364<br>−0.1335 (−3.3623%) | 3.7502<br>−0.2197 (−5.5340%) |
| Dutch | 4.4896 | 4.1896 | −0.2999 | −6.6810% | 4.1858<br>−0.3037 (−6.7653%) | 4.2102<br>−0.2793 (−6.2220%) | 4.1360<br>−0.3535 (−7.8742%) |
| PubMed | 2.8254 | 2.8255 | +0.0001 | +0.0027% | 2.8230<br>−0.0024 (−0.0837%) | 2.8335<br>+0.0081 (+0.2875%) | 2.8205<br>−0.0049 (−0.1741%) |
| French | 3.8401 | 3.7304 | −0.1097 | −2.8569% | 3.7248<br>−0.1153 (−3.0036%) | 3.7482<br>−0.0919 (−2.3936%) | 3.7280<br>−0.1121 (−2.9197%) |
| Web | 3.4696 | 3.5214 | +0.0518 | +1.4922% | 3.5144<br>+0.0448 (+1.2907%) | 3.5477<br>+0.0780 (+2.2487%) | — |
| C4 | 3.4203 | 3.4793 | +0.0589 | +1.7232% | 3.4716<br>+0.0513 (+1.5006%) | 3.5027<br>+0.0824 (+2.4095%) | — |
| Pile | 3.0800 | 3.0614 | −0.0186 | −0.6028% | 3.0522<br>−0.0278 (−0.9022%) | 3.1005<br>+0.0206 (+0.6686%) | — |
| **Five trained domains** | 3.4825 | 3.2994 | −0.1832 | −5.2593% | 3.2908<br>−0.1918 (−5.5064%) | 3.3242<br>−0.1584 (−4.5472%) | 3.2561<br>−0.2264 (−6.5014%) |
| **Three general sets** | 3.3233 | 3.3540 | +0.0307 | +0.9243% | 3.3461<br>+0.0228 (+0.6853%) | 3.3836<br>+0.0603 (+1.8157%) | — |
| **All eight sets** | 3.4228 | 3.3199 | −0.1030 | −3.0079% | 3.3115<br>−0.1113 (−3.2520%) | 3.3465<br>−0.0763 (−2.2305%) | — |

</details>

### Six rank-16 LoRAs, day 73

![GPT-2-Medium CE by dataset for six rank-16 LoRAs, day 73](../tables/medium-six-73.svg)

<details>
<summary>Show numerical values</summary>

| Dataset | Base CE | Top-2 CE | Δ CE | Δ % | Top-3 | Top-1 | Known domain |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Python | 2.2876 | 1.9758 | −0.3118 | −13.6312% | 1.9694<br>−0.3183 (−13.9120%) | 2.0304<br>−0.2572 (−11.2452%) | 1.8603<br>−0.4273 (−18.6796%) |
| German | 3.9699 | 3.7853 | −0.1847 | −4.6513% | 3.7777<br>−0.1922 (−4.8425%) | 3.8204<br>−0.1495 (−3.7666%) | 3.7446<br>−0.2253 (−5.6750%) |
| Dutch | 4.4896 | 4.1726 | −0.3170 | −7.0607% | 4.1657<br>−0.3239 (−7.2140%) | 4.2120<br>−0.2775 (−6.1811%) | 4.0901<br>−0.3994 (−8.8964%) |
| PubMed | 2.8254 | 2.8433 | +0.0179 | +0.6331% | 2.8397<br>+0.0143 (+0.5050%) | 2.8556<br>+0.0302 (+1.0680%) | 2.8435<br>+0.0181 (+0.6390%) |
| French | 3.8401 | 3.7466 | −0.0935 | −2.4360% | 3.7436<br>−0.0965 (−2.5131%) | 3.7576<br>−0.0825 (−2.1485%) | 3.7378<br>−0.1024 (−2.6656%) |
| Web | 3.4696 | 3.5786 | +0.1090 | +3.1410% | 3.5676<br>+0.0980 (+2.8231%) | 3.6125<br>+0.1429 (+4.1177%) | — |
| C4 | 3.4203 | 3.5587 | +0.1384 | +4.0463% | 3.5473<br>+0.1270 (+3.7130%) | 3.5875<br>+0.1672 (+4.8880%) | — |
| Pile | 3.0800 | 3.1307 | +0.0508 | +1.6490% | 3.1191<br>+0.0392 (+1.2714%) | 3.1670<br>+0.0870 (+2.8252%) | — |
| **Five trained domains** | 3.4825 | 3.3047 | −0.1778 | −5.1063% | 3.2992<br>−0.1833 (−5.2641%) | 3.3352<br>−0.1473 (−4.2303%) | 3.2553<br>−0.2273 (−6.5259%) |
| **Three general sets** | 3.3233 | 3.4227 | +0.0994 | +2.9907% | 3.4113<br>+0.0880 (+2.6491%) | 3.4557<br>+0.1324 (+3.9827%) | — |
| **All eight sets** | 3.4228 | 3.3489 | −0.0739 | −2.1582% | 3.3413<br>−0.0816 (−2.3829%) | 3.3804<br>−0.0424 (−1.2400%) | — |

</details>
