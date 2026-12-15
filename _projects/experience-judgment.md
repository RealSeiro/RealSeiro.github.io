---
title: "Can an Agent's Judgment Improve from Experience?"
description: Testing whether a world-model-trained agent makes better decisions when it keeps falsifiable beliefs about what it has seen.
date: 2026-12-15
period: Nov – Dec 2026
role: Solo project
status: Completed
featured: true
stack: [Python, PyTorch, ALFWorld, LLM agents]
tags: [reinforcement learning, self-improvement, agents]
links:
  - name: Code on GitHub
    url: https://github.com/RealSeiro/rsi_wm-ppo
---

## Summary

A loop where AI improves AI only works if the system can tell which change is worth trying. I think that judgment is the bottleneck. People get good judgment from experience. Current reinforcement learning, though, mostly gives the model one outcome score per attempt, which is a thin signal to learn from.

So the question for this project is simple: **does an agent's judgment actually get better from experience?**

**Approach.** I re-implemented **EvoBelief**, where the agent keeps explicit beliefs that later evidence can prove wrong, and tested it in two settings with the model weights frozen:

- **ALFWorld**, a text-based household task benchmark: EvoBelief on top of a publicly released **WM-PPO** model, compared with the same model without learned rules (134 games, 2 runs).
- **A literature-based research loop**: a 4B model proposes a plan, searches papers for evidence against it, and repairs the weakest premise.

**Results.**

- **Efficiency improved**: 1.52 fewer steps per episode (95% CI [−2.39, −0.69]) and about 10% fewer LLM calls.
- **Success rate did not clearly improve**: +1.9 pp (95% CI [−0.7, +4.5], p = 0.267), within run-to-run noise.
- **The research loop ran end to end**, but the frozen model still misread negated claims and swapped hard problems for easier ones.

**Takeaway.** Beliefs kept outside the model can make it more efficient, but they did not fix its judgment. The next step is to bring this process into RL training, so that what the agent learns ends up in its weights.

This was my senior-team project for Aing, the AI club at Gachon University. The full write-up below is in Korean.

# 경험으로 판단을 배우는 AI
## 서론
### 1. What is RSI!
사람은 진화를 통해서 지능을 얻었습니다. 자연이라는 환경에서 수억년동안 무작위탐색을 통해 지능을 얻었습니다. 그렇다면 ai도 이런 진화를 통해서 지능을 얻을 수 있지 않을까요? 이에 ai에게 진화알고리즘을 적용해 더 좋은 학습 알고리즘을 찾으려는 노력은 많았지만, 무작위 탐색을 통한 진화는 매우 비효율적인 과정이기에 대부분 좋은 결과를 얻지 못했습니다. 그렇다면, llm이 추론을 통해서 진화를 하는건 어떨까요?, llm 추론을 통한 효율적인 진화, 그게 rsi입니다.

![진화와 RSI](assets/img/rsi-01-evolution.png)

그렇다면 이런 rsi는 현재 왜 안되는걸까요. 무엇이 문제일까요
### 2. 문제 정의 
**이 문제가 왜 중요한가**
   현재 ai 연구 자동화 루프(rsi)의 병목은 검증입니다. 수학을 보면 알겠지만, 검증이 매우 빠르다면, ai가 쏟아내는 압도적인 아이디어를 다 빠르게 검증해서 빠르게 피드백을 줄 수 있다면, ai는 빠르게 정답을 찾아낼 수 있습니다. 최근 OpenAI가 AI로 찾은 나비에-스토크스 난제의 증명을 발표한 것처럼 말이죠(아직 수학자들이 검토하고 있습니다, [Kavas, 2026](#ref-kavas2026)). 하지만 현실은 검증이 그렇게 빨리 될 수 가 없습니다. ai가 ai를 연구하는 자동화 루프에서는 ai가 가설을 내놓고, 그걸 실제로 검증하고 피드백을 주는데 시간이 걸립니다. 이렇게 현실의 대부분의 것들은 검증에 시간이 많이 걸리기에, rsi의 진짜 병목은 어떤 가설을 밀고 나가서 검증하고, 그 가설 위에 무엇을 쌓고, 언제 멈출지, 즉 판단이 병목입니다.([Wang et al., 2026a](#ref-wang2026a))

![판단이 병목인 이유](assets/img/rsi-02-bottleneck.png)

* 현재 AI는 어떤 순간에 어떻게 판단해야 할지 몰라, 약한 가설을 과신(자기 확증 루프)하거나 탐색 범위가 좁아지는 수렴(다양성 붕괴)혹은 붕괴(모델 붕괴)에 도달합니다.([Chen et al., 2026](#ref-chen2026))

    ![세 가지 실패 모드](assets/img/rsi-03-failure-modes.png)

* 그렇다면 판단은 뭘까요, 판단을 어떻게 키울 수 있을까요? 판단은 행동이 외부 환경과 에이전트 자신의 내부 상태에 미치는 영향을 예측하고, 실행 결과와의 오차를 통해 그 예측을 수정해 나가는 경험의 반복으로 성장합니다. ([Clark, 2013](#ref-clark2013); [Seth, 2013](#ref-seth2013)). 특히 이러한 예측이 경험하지 못한 새로운 상황(OOD)으로 일반화되려면, 개별 사례의 표면적 패턴이 아니라 환경의 인과적·구조적 원리를 압축하여 내부 월드 모델로 형성해야 합니다.([Behrens et al., 2018](#ref-behrens2018); [Richens & Everitt, 2024](#ref-richens2024)). 즉 컨텍스트에서 자연어로 기록하는 것이 아닌 모델의 가중치($$\theta$$)에 내재되어야합니다. ([Xu et al., 2026](#ref-xu2026)).

    ![판단이 자라는 과정](assets/img/rsi-04-judgment.png)

### 3. 기존 SOTA는 왜 실패하는가
*  그러나 기존의 자기 개선 연구들(예: [RWM](#ref-wang2026b))은 과거의 실험 이력을 외부 장기 기억이나 프롬프트 컨텍스트($$C$$)에 누적하여 판단을 보정하려 시도합니다.이러한 인컨텍스트(in-context) 기반 기억은 본질적으로 두 가지 한계에 부딪힙니다. 첫째, 컨텍스트의 유한한 용량과 주의력 포화로 인해 축적된 경험을 무한정 투입할 수 없으며, 반복적인 문맥 요약은 절차적 교정 지식을 빠르게 소실시킨다 ([Dennis et al., 2026](#ref-dennis2026)). 둘째, 더 근본적으로 외부 컨텍스트는 이미 가중치에 학습된 규칙을 호출할 뿐 새로운 인과 원리를 압축·생성하지 못하므로, 낯선 환경에서의 조합적 일반화(compositional generalization)로 이어지지 못합니다. ([Xu et al., 2026](#ref-xu2026)). 최근 이러한 한계를 극복하기 위해 단기 문맥을 오프라인 가중치로 통합하려는 시도(예: [_Language Models Need Sleep_](#ref-behrouz2026), Google)도 제안되었으나, 내부 미세조정 루프에 따른 막대한 연산 비용으로 인해 범용 대형 모델에 적용하기에는 아직 한계가 뚜렷합니다. 강화학습으로 모델을 직접 학습시키는 [LM2LM](#ref-lin2026)도 나왔지만, 예측한 이득 점수 하나를 보상으로 쓰기 때문에 하나의 경험에서 얻는 신호는 여전히 단일 스칼라에 머뭅니다. 결국 경험으로부터 일반화 가능한 판단 원리를 심어주기 위해서는 외부 기억이나 하네스에 의존하는 것이 아니라, 에이전트가 환경과 직접 상호작용하며 피드백을 가중치로 압축하는 **강화학습(RL) 단계**에서 근본적인 해법을 찾아야 합니다.

    ![컨텍스트와 가중치](assets/img/rsi-05-context-vs-weights.png)

* 그러나 PPO나 GRPO와 같은 현재의 LLM 강화학습은 에피소드 말미의 단일 스칼라 보상 최대화에만 집중하기 때문에, 행동 과정에서 환경과 상호작용하며 발생하는 풍부한 인과적 학습 신호를 대부분 폐기합니다. ([Yu et al., 2026](#ref-yu2026)).반면 인간의 뇌가 단 한 번의 경험에서 높은 밀도로 판단을 배우는 이유는, 뇌가 외재적 보상 최대화가 아닌 ‘예측 오차(놀라움)의 최소화’라는 단일 원리(Free-Energy Principle)로 작동하기 때문입니다.([Friston, 2010](#ref-friston2010)). 이 원리 아래에서 뇌는 행동에 따른 외부 환경과 내부 상태의 변화를 끊임없이 예측하고, 실제 결과와의 오차를 두 가지 방향으로 해소합니다. 첫째는 오차에 맞춰 **내부 생성 모델(월드 모델)의 파라미터를 수정·압축하는 학습**이며, 둘째는 환경에 직접 개입해 불확실성을 줄이고 예측을 검증하는 능동추론(Active Inference)입니다. ([Friston, 2010](#ref-friston2010)).

    ![예측 오차의 두 방향](assets/img/rsi-06-prediction-error.png)

* 인간이 단 한 번의 경험에서도 이토록 밀도 높게 배울 수 있는 근본적인 이유는 **체화된 신체(body)를 매개로 매 순간 연속적인 외부·내부 신호를 공급받기 때문**입니다. ([Seth & Friston, 2016](#ref-seth2016); [Barrett, 2017](#ref-barrett2017)). 뇌는 신체와 분리되어 세상을 추상적으로 계산하는 것이 아니라, 몸을 통해 외부 감각(외수용)과 신체 내부 상태(내수용)를 동시에 관측하며 *"내 행동이 외부 세상을 어떻게 바꾸고, 바뀐 세상이 나에게 어떤 영향을 미치며, 그 결과 내 내부 상태가 어떻게 변할지"*를 매 순간 연쇄적으로 예측합니다. ([Seth & Friston, 2016](#ref-seth2016)).

    ![몸을 매개로 한 예측](assets/img/rsi-07-body.png)


* 이 과정에서 **감정, 기억, 회고**는 별개의 부가 기능이 아니라 모두 이 예측 오차를 처리하고 압축하는 단일 메커니즘의 일부로 작동합니다. 행동 직후 외부와 내부에서 동시에 쏟아지는 예측 오차는 신체적·정서적 신호(**감정**)로 즉각 부호화되어 해당 경험의 중요도와 불확실성을 알려주며, 뇌는 과거의 예측 오차들을 저차원의 추상적 요약 형태로 **기억**에 통합·압축해 둡니다. ([Barrett, 2017](#ref-barrett2017)). 나아가 뇌는 실제 행동 전후로 *"다르게 행동했다면 어땠을까"*를 따지는 반사실적 추론(회고)을 통해 하나의 경험에서 예측 오차를 반복적으로 정제합니다. ([Seth & Friston, 2016](#ref-seth2016)). 그 결과 인간은 단 한 번의 시행착오만으로도 세상의 인과 구조(월드 모델)와 내부 가치 기준(직관)을 동시에 갱신하며, 이는 다음 상황에서 방대한 탐색 없이도 즉각 방향을 잡는 판단력으로 이어집니다.

    ![감정, 기억, 회고](assets/img/rsi-08-emotion-memory.png)


* 반면 현재의 LLM 강화학습(PPO, GRPO)은 이러한 신체적·내부적 신호 채널 없이 에피소드 끝의 단일 스칼라 보상만 관측하므로, 하나의 경험에서 얻을 수 있는 정보량이 본질적으로 희소할 수밖에 없습니다. ([Yu et al., 2026](#ref-yu2026)).

    ![희소한 신호와 고밀도 신호](assets/img/rsi-09-sparse-vs-dense.png)


## 본론 — 방법론

### 1. 해결책의 핵심 원리는 무엇인가

* 서론에서 확인했듯 현재의 강화학습(PPO, GRPO)과 사람이 진짜 경험에서 배우는 방식에는 근본적인 차이가 있습니다. 기존 LLM 강화학습은 에피소드 끝의 단일 스칼라 보상만 보기 때문에 하나의 경험에서 얻는 정보가 극도로 희소하지만, 사람은 하나의 경험 안에서도 _‘내 행동이 세상을 어떻게 바꾸는가’_, *‘그 변화가 나(내 목표와 상태)에게 어떤 영향을 끼치는가’*를 예측하고 틀리고 고치며 하나의 경험에서 고밀도 학습 신호를 뽑아냅니다. 본 연구는 이 원리에 가장 근접한 출발점으로 **WM-PPO**([Gao et al., 2026](#ref-gao2026))를 선택하고, 여기에 불확실성을 줄이는 반증 기반 능동학습 구조인 **EvoBelief**([Wang et al., 2026c](#ref-wang2026c))를 결합합니다.

    ![WM-PPO와 EvoBelief의 역할](assets/img/rsi-10-two-signals.png)

### 2. 구현 및 테스트
- 먼저 **WM-PPO**는 하나의 경험에서 추출하는 정보량을 극대화하기 위해 표준 PPO에 학습 가능한 월드 모델($$p_\phi$$)을 추가한 구조입니다. 매 스텝 정책이 샘플링한 $$K$$개 후보 행동 중 첫 번째만 실행하되, 월드 모델이 각 후보에 따른 외부 관측 변화($$\hat{o}_{t+1}$$)를 예측하고, PPO의 크리틱($$V_\psi$$)이 그 변화가 에이전트 자신의 최종 성공 확률(목표 가치)에 어떤 영향을 미치는지 평가합니다. 즉, 실행하지 않은 대안 행동까지 포함해 *세상의 변화($$p_\phi$$)*와 *그 변화가 나에게 미치는 가치 영향($$V_\psi$$)*을 함께 예측·비교하고 실제 분기(branch) 결과 기반 신뢰도 게이트($$w_\ell$$)로 오차를 걸러냄으로써, 실패한 에피소드를 포함한 모든 전이로부터 정책 어드밴티지와 크리틱 타깃을 고밀도로 추출해 가중치($$\pi_\theta$$)에 압축합니다.

    ![WM-PPO 후보 평가](assets/img/rsi-11-wmppo.png)

    ![신뢰도 게이트](assets/img/rsi-12-gate.png)

    
- 그러나 WM-PPO만으로는 서론의 원리를 완전히 구현하기에 두 가지 빈틈이 남습니다.([논문 Section 7](#ref-gao2026)). 첫째, 월드 모델($$p_\phi$$)이 다음 관측을 단일 greedy 예측으로만 내놓아 불확실성을 표현하지 못하며, 이미 본 정보 전이는 99.7% 정확히 맞히지만 처음 보는 대상이 드러나는 상황에서는 정확도가 26%로 급락합니다. 둘째, 크리틱($$V_\psi$$)이 평가하는 ‘나에게 미치는 영향’ 역시 여전히 최종 보상(0/1) 기반 성공 확률에 묶여 있고, 추론 시점에는 정책만 단독 실행되므로 낯선 오차에 부딪혔을 때 가설을 세우고 반증으로 수정하는 능동학습 루프가 작동하지 않습니다. 본 연구는 바로 이 빈틈을 메우기 위해, 환경 역학을 반증 가능한 가설 $$H = (C \wedge A \Rightarrow Y)$$로 세우고 독립된 반복 검증을 통과한 규칙만 채택하며 반례 시 조건 $$C$$를 좁히거나 폐기하는 **EvoBelief**를 결합했습니다.

    ![WM-PPO의 빈틈과 EvoBelief](assets/img/rsi-13-gap.png)

- 먼저 이 결합 구조가 실제로 판단력을 끌어올리는지 검증하기 위해 **[ALFWorld](#ref-shridhar2020)**(`valid_unseen` 134개 전체 게임)를 첫 번째 테스트베드로 선택했습니다. ALFWorld는 단순히 정답 텍스트를 맞히는 문제가 아니라, 부분 관측(partial observability) 환경에서 처음 보는 방 구조를 탐색하며 물체 위치를 추론하고, 세척·가열·냉각·운반 같은 다단계 인과 절차를 스스로 결정하며 잘못된 반복(루프)에서 빠져나와야 하는 **순차적 판단 벤치마크**이기 때문입니다.

    ![ALFWorld가 요구하는 판단](assets/img/rsi-14-alfworld.png)

    
- 이 환경 위에 로컬 RTX 5070(12GB VRAM)으로 `Qwen3-4B-Instruct-2507` 기반 WM-PPO 공식 체크포인트(`wmppo_run1_it036`, Policy LoRA + World Model LoRA)를 올리고, 추론 단계에서 작동하는 EvoBelief 신념 저장소($$W_t$$)를 결합했습니다. 에이전트는 에피소드를 순차적으로 수행하며 환경과의 상호작용을 관찰해 반증 가능한 규칙을 스스로 추출·검증하고(수동 관찰만으로 `goto`, `open`, `take`, `move`, `clean`, `cool`, `heat` 등 10개 핵심 규칙 커밋), 매 스텝 행동 선택 시 **① 검증된 규칙 기반 BFS 계획 → ② 무효 행동(`noeffect`) 거부(veto) → ③ 동일 상태 루프 탈출 → ④ 기존 WM-PPO 정책 초안** 순으로 판단을 보정합니다. 공정한 비교를 위해 대조군(`Frozen WM`)은 동일한 정책·후보($$K=4$$)·월드 모델을 쓰되 검증된 규칙만 비활성화한 매칭 조건으로 설정해 2회 반복 평가했습니다.

    ![행동 선택 순서와 대조군](assets/img/rsi-15-decision.png)

    
- 실제로 WM-PPO 위에 EvoBelief를 결합한 결과, 전반적인 판단 효율과 성능이 상승하는 흐름이 확인되었습니다. 성공률은 대조군 대비 Run 1에서 `85.8% → 88.1% (+2.2 pp)`, Run 2에서 `88.1% → 89.6% (+1.5 pp)`로 2회 평균 `86.9% → 88.8% (+1.9 pp)`까지 올라갔고, 특히 에피소드당 스텝 수는 평균 **`-1.52 steps`**(95% CI `[-2.39, -0.69]`), LLM 호출 횟수는 약 **10%**(`53.4 → 47.9`회) 유의하게 줄어들었습니다. 특히 `heat`, `cool`, `pick-two`처럼 절차가 복잡한 태스크에서 빠진 단계를 채워 넣거나 이미 확인한 물체로 바로 이동하고 루프를 탈출하는 등, EvoBelief가 의도한 판단 보정 메커니즘이 실제로 작동해 성능을 끌어올렸습니다.

    ![실험 1 결과](assets/img/rsi-16-exp1.png)

    
- 그러나 실험 1에는 핵심 가설을 정면으로 입증하기에 너무 명확한 한계가 있었습니다. 제가 검증하고자 했던 가설은 “하나의 경험에서 환경 예측(WM)·가치 평가(PPO)·반증적 회고·능동추론의 고밀도 신호를 모두 추출해 학습에 녹여내면 하나의 경험에서 얻는 정보량이 늘어나 판단력이 근본적으로 향상된다”는 것이었지만, 실험 1은 EvoBelief를 강화학습(RL) 단계에 통합한 것이 아니라 이미 학습된 WM-PPO 가중치 위에 **사후(post-hoc) 하네스로만** 얹었습니다. 그 결과 성공률 상승폭(`+1.9 pp`, 95% CI `[-0.7, +4.5]`, $$p = 0.267$$)도 대조군 자체의 실행 간 노이즈(`2.2 pp`) 범위 안에 머물러 내 가설의 참·거짓을 확정할 수 없었고, 무엇보다 ALFWorld는 정답 시뮬레이터가 주어진 닫힌 게임 환경일 뿐 실제 자율 연구(RSI) 루프가 아니었습니다.

    ![통합 학습과 사후 결합](assets/img/rsi-17-posthoc.png)

    
- 그럼에도 불구하고 본 연구는 **실제 RSI 루프 위에서 이 반증·신념 갱신 구조가 과연 돌아가는지**를 직접 확인하고자 두 번째 실험으로 넘어갔습니다. 이상적으로는 Karpathy의 [`autoresearch`](#ref-karpathy2026)처럼 에이전트가 코드를 수정하고 모델을 반복 학습·검증하는 루프를 돌려야 하지만, 로컬 환경의 연산량 한계(RTX 5070 12GB VRAM, 4B급 모델)상 실제 모델 학습 루프를 돌리는 것은 불가능했습니다. 이에 내 연산량 안에서 구현 가능한 형태로, 실제 코드 실행 대신 **학술 검색(OpenAlex · arXiv · Semantic Scholar) 초록을 외부 현실 피드백으로 삼아 `Qwen3.5-4B`가 초지능 AI(ASI) 정렬 계획의 가설을 세우고 문헌 반박으로 신념을 갱신하는 경량 RSI 루프**를 직접 구축했습니다.

    ![경량 RSI 루프](assets/img/rsi-18-light-rsi.png)

    
- 물론 실제 실험 검증이 빠진 가설 수립 단계였기에 완전한 RSI 루프라고 볼 수는 없었습니다. 그러나 실험 1과 동일한 `EvoBelief` 엔진(`evobelief/belief.py` → `ResearchBelief`)을 그대로 적용해 돌려본 결과, 개방형 연구에서 이 루프가 어떻게 무너지고 어떻게 작동하는지가 선명하게 드러났습니다. 매 라운드 주장을 통째로 다시 쓰는 평면 루프(v2, 30라운드, 119개 주장)에서는 판정된 주장 생존율이 `0.81 → 0.50`으로 하락하고 생성기가 검색에 걸리지 않는 조어(coined jargon)로 평가를 회피하거나(주장당 논문 `1.77 → 1.02`편, 미판정 `66/119`) 반론 이름만 덧붙이는 표면적 패치(`13 → 20`건)에 빠지며 실패했습니다. 반면 계획을 영구 논증 트리(`목표 ← S1~S3 ← 메커니즘 ← 원자적 전제 6개`)로 고정하고 라운드당 약한 전제 1개만 Thinking 모드로 수리하며 처치·대조 능동 실험(49건)을 붙인 트리 루프(v3, 20라운드)에서는 매 라운드 전제 `4~5/6`개를 유지하면서 조건 $$C$$까지 학습된 반론 규칙 **2건**을 검증하고 **3회 veto**, 전제 수정 **19회** 및 메커니즘 교체 **1회**를 이끌어내며 구조적 폐루프가 실제로 작동함을 확인했습니다.

    ![v2와 v3 비교](assets/img/rsi-19-v2-v3.png)

### 3. 공정하게 평가했는가 및 한계점
- 결론부터 말하면, 본 연구의 평가가 핵심 가설을 **완전하고 공정하게 검증한 통합 평가라고 보기는 어렵습니다.** 실험 1 내부에서 `WM-PPO + EvoBelief`와 대조군(`Frozen WM`)을 비교할 때는 동일한 정책·후보($$K=4$$)·월드 모델을 공유해 조건 간 비교 자체는 공정하게 통제했지만, 정작 제가 검증하고자 했던 “WM-PPO와 EvoBelief의 통합 학습”은 수행하지 못했습니다. 이미 WM-PPO로 학습이 끝난 고정 가중치 위에 추론 하네스 단계에서만 작동하는 EvoBelief를 사후적으로(post-hoc) 결합해 평가했기 때문입니다. 실험 2 역시 RTX 5070(12GB VRAM)과 `Qwen 4B`라는 연산량 한계 때문에 실제 코드 실행과 모델 학습 검증을 생략하고 학술 검색을 환경 피드백으로 삼았으며, `Qwen3.5-4B`의 가중치를 완전히 고정한 채 외부 신념 저장소와 논증 트리 하네스만으로 루프를 돌렸습니다.
    
- 이로 인해 서론에서 지적한 **컨텍스트($$C$$)와 가중치($$\theta$$)의 단절**이 두 실험 안에서 그대로 드러났습니다. 실험 1에서는 에피소드 중 가설을 검증·수정하며 얻은 오차 신호가 모델의 가중치($$\theta$$)로 압축되지 못하고 하네스 계층에만 머물렀으며, WM-PPO 역시 학습 과정에서 불확실성 해소나 정보 이득에 관한 능동추론 신호를 전혀 받지 못한 채 따로 학습되었습니다.

    ![컨텍스트와 가중치의 단절](assets/img/rsi-20-c-theta.png)

    
- 실험 2에서는 **가중치가 고정된 모델 위에 하네스만 얹을 때 발생하는 판단 병목**이 훨씬 적나라하게 노출되었습니다. 영구 논증 트리와 EvoBelief로 구조를 바로잡은 v3에서도 모델 자체의 세 가지 한계가 그대로 남았습니다. 첫째, 4B 비사고 판정기가 부정문 주장(_"AI는 종료 명령을 흉내 낼 수 없다"_)의 극성을 뒤집어 반박 논문을 지지로 오판하거나, 지지 논문을 반례로 잘못 분류해 가설을 폐기하는 극성 오류를 일으켰습니다. 둘째, 생성기가 문헌이 거의 없는 물리 격리 하드웨어 주장으로 도피하거나, 19라운드 메커니즘 교체 시 *"인간 가치 명세"*라는 본질적 난제를 *"명세의 내부 일관성/결정 가능성"*이라는 쉬운 문제로 바꿔치기(goalpost shifting)해 버렸습니다. 셋째, 능동 실험에서 처치 검색(`실패 8 / 유지 18`)과 대조 검색(`실패 7 / 유지 16`)의 비율이 거의 동일해, 증거량만 늘었을 뿐 가설을 가르는 대조 변별 신호를 만들어내지 못했습니다.

    ![세 가지 판단 병목](assets/img/rsi-21-three-limits.png)


* ### 4. 기존 방법보다 얼마나 나은가

- 실험 1(ALFWorld)에서 `WM-PPO + EvoBelief`는 기존 방법 대비 **성공률 면에서는 다소 애매한 상승**에 머물렀습니다. 대조군(`Frozen WM`) 대비 Run 1 `88.1% vs 85.8% (+2.2 pp)`, Run 2 `89.6% vs 88.1% (+1.5 pp)`, 2회 통합 `88.8% vs 86.9%`로 **`+1.9 pp`**(WM-PPO 단일 정책 `85.1%` 대비 `+3.7 pp`) 상승하기는 했으나(95% CI `[-0.7, +4.5]`, McNemar $$p = 0.267$$), 이는 동일 대조군의 실행 간 디코딩 노이즈(`2.2 pp`) 범위 이내이므로 기존 방법을 압도하는 통계적 우위라고 말하기는 어렵습니다. 원논문 EvoBelief가 `+23.9~31.3 pp`라는 큰 폭의 상승을 보였던 것은 시작 성공률이 42~45%로 낮았고 비허용 행동이 섞인 환경이었기 때문이며, 본 실험의 WM-PPO는 이미 RL 단계에서 정책 `85.1%`, 월드 모델 효과 예측 정확도 `98.3~98.7%`까지 환경 역학을 가중치에 강하게 내재화해 둔 상태였기 때문입니다.

    ![성공률 상승폭](assets/img/rsi-22-gain-context.png)

    
- 반면 **의사결정 효율성 측면에서는 기존 방법보다 분명히 나은 결과**를 보였습니다. 통합 기준 에피소드당 스텝 수가 **`-1.52 steps`** 유의하게 단축되었고(95% CI `[-2.39, -0.69]`, 단축 49게임 vs 증가 25게임), LLM 호출 횟수도 약 **10%**(`53.4 → 47.9`회) 절감되었습니다. 특히 `heat`, `cool`, `pick-two`처럼 절차가 긴 태스크에서 빠진 단계를 즉시 채워 넣거나 이미 확인한 물체로 바로 이동하고 동일 상태 루프를 탈출하는 등, 불필요한 시행착오를 줄이는 효과는 일관되게 확인되었습니다.

    ![의사결정 효율](assets/img/rsi-23-efficiency.png)

    
- 실험 2(문헌 기반 RSI 루프)에서도 **구조적 진척 축적 면에서는 기존 평면 루프(v2)보다 뚜렷한 개선**을 보였습니다. 매 라운드 주장을 통째로 다시 쓰는 평면 루프(v2)는 생존율이 `0.81 → 0.50`으로 무너지고(조어 회피로 관련 논문 `1.77 → 1.02`편, 미판정 `66/119`) 검증 규칙의 계획 개입도 전무했던 반면, 영구 논증 트리와 EvoBelief를 결합한 v3에서는 매 라운드 전제 `4~5/6`개를 유지하며 조건 $$C$$까지 학습된 반론 규칙 **2건**을 검증하고 **3회 veto**, 전제 수리 **19회** 및 메커니즘 교체 **1회**를 이끌어내며 *증거 축적 → 규칙 커밋 → 전제 veto → 수리*라는 폐루프가 실제로 작동함을 입증했습니다. 다만 3번에서 짚었듯 가중치가 고정된 4B 모델의 판정 극성 오류와 문제 바꿔치기 때문에, 최종 계획의 본질적 품질을 압도적으로 끌어올리는 데는 여전히 한계가 남았습니다.

## 결론 
### 1. 결국 무엇을 남겼는가
- 본 연구는 완성된 최종 모델을 내놓기보다, *“경험으로 판단을 배우는 AI”*가 가야 할 정확한 경로와 실증적 경계선을 확인했습니다. 실험 1(ALFWorld)은 WM-PPO로 행동의 결과와 목표 가치를 가중치에 압축한 모델 위에 반증 기반 신념 갱신(EvoBelief)을 얹을 때 의사결정 효율(`-1.52 steps`, LLM 호출 10% 절감)이 실제로 향상됨을 보였지만, 추론 단계 하네스 결합만으로는 성공률의 천장(`+1.9 pp`, 비유의)을 뚫기 어렵다는 점을 확인했습니다. 실험 2(문헌 기반 RSI 루프) 역시 영구 논증 트리와 EvoBelief로 *증거 축적 → 규칙 커밋 → 전제 veto → 수리*라는 개방형 폐루프가 실제로 돌아감을 입증했으나, 가중치가 고정된 상태에서는 모델이 조어 회피, 문제 바꿔치기, 판정 극성 오류 같은 근본적 판단 실패를 스스로 교정하지 못한다는 사실을 분명히 드러냈습니다.

    ![두 실험이 남긴 것](assets/img/rsi-24-takeaway.png)

- 두 실험의 한계가 함께 가리키는 결론은 명확합니다. 현재 추론·하네스 단계에만 분리되어 있는 EvoBelief의 **가설 수립, 반례 기반 조건 좁히기(scope narrowing), 대조 실험 및 불확실성 해소(능동추론) 과정 자체를 WM-PPO와 같은 강화학습(RL) 루프 내부로 통합해야 합니다.** WM-PPO의 단일 greedy 예측($$p_\phi$$)이 놓치는 불확실성과 최종 보상(0/1) 기반 크리틱($$V_\psi$$)이 포착하지 못하는 정보 이득·반증 신호를 강화학습의 보상 및 어드밴티지 루프 안으로 끌어내릴 때, 에이전트가 예측하고 틀리고 고치며 얻은 판단 원리가 일시적 컨텍스트($$C$$)가 아닌 모델의 가중치($$\theta$$)로 압축됩니다.

    ![다음 단계](assets/img/rsi-25-future.png)

- 결국 검증 비용이 크고 정답 시뮬레이터가 없는 현실의 자율 연구 루프에서 병목을 뚫는 힘은 더 정교한 프롬프트나 외부 기억이 아니라, **하나의 경험에서 환경 변화·가치 영향·반증적 회고·불확실성 해소를 함께 학습해 가중치에 내재화하는 구조**에 있습니다. 본 연구는 그 결합의 가능성과 사후 하네스 방식의 구조적 한계를 동시에 실증함으로써, 다음 단계인 ‘능동추론 통합형 강화학습’으로 나아가기 위한 직접적인 근거와 설계 기준을 남겼습니다.

## 참고문헌

- <span id="ref-barrett2017"></span>Barrett, L. F. (2017). [The theory of constructed emotion: an active inference account of interoception and categorization](https://doi.org/10.1093/scan/nsw154). *Social Cognitive and Affective Neuroscience, 12(1), 1–23*.
- <span id="ref-behrens2018"></span>Behrens, T. E. J., Muller, T. H., Whittington, J. C. R., Mark, S., Baram, A. B., Stachenfeld, K. L., & Kurth-Nelson, Z. (2018). [What Is a Cognitive Map? Organizing Knowledge for Flexible Behavior](https://doi.org/10.1016/j.neuron.2018.10.002). *Neuron, 100(2), 490–509*.
- <span id="ref-behrouz2026"></span>Behrouz, A., Hashemi, F., Javanmard, A., & Mirrokni, V. (2026). [Language Models Need Sleep: Learning to Self-Modify and Consolidate Memories](https://arxiv.org/abs/2606.03979). *arXiv:2606.03979*.
- <span id="ref-chen2026"></span>Chen, M., Wang, L., & Qu, B. (2026). [Recursive Self-Improvement in AI: From Bounded Self-Refinement to Autonomous Research Loops](https://arxiv.org/abs/2607.07663). *arXiv:2607.07663*.
- <span id="ref-clark2013"></span>Clark, A. (2013). [Whatever next? Predictive brains, situated agents, and the future of cognitive science](https://doi.org/10.1017/S0140525X12000477). *Behavioral and Brain Sciences, 36(3), 181–204*.
- <span id="ref-dennis2026"></span>Dennis, S., Shabahang, K., Guo, H., & Patil, R. (2026). [Beyond Inference-Only Deployment: Comparing Weight-Based Consolidation Against Cascading Compaction](https://arxiv.org/abs/2605.24657). *arXiv:2605.24657*.
- <span id="ref-friston2010"></span>Friston, K. (2010). [The free-energy principle: a unified brain theory?](https://doi.org/10.1038/nrn2787). *Nature Reviews Neuroscience, 11(2), 127–138*.
- <span id="ref-gao2026"></span>Gao, C., Zhang, Z., Jin, D., Pan, Y., & Zhou, D. (2026). [Learning to Act with World Models by Valuing What Comes Next](https://arxiv.org/abs/2611.12200). *arXiv:2611.12200*.
- <span id="ref-karpathy2026"></span>Karpathy, A. (2026). [autoresearch](https://github.com/karpathy/autoresearch). *GitHub*.
- <span id="ref-kavas2026"></span>Kavas, H. N. (2026). [Mathematicians still checking the Navier-Stokes proof that OpenAI claims to have solved](https://www.tuftsdaily.com/article/2026/09/mathematicians-still-checking-the-navier-stokes-proof-that-openai-claims-to-have-solved). *The Tufts Daily*.
- <span id="ref-lin2026"></span>Lin, M., Wang, Z., Liu, Z., et al. (2026). [Language Models Learn to Improve Language Models](https://arxiv.org/abs/2610.23344). *arXiv:2610.23344*.
- <span id="ref-richens2024"></span>Richens, J., & Everitt, T. (2024). [Robust agents learn causal world models](https://arxiv.org/abs/2402.10877). *arXiv:2402.10877*.
- <span id="ref-seth2013"></span>Seth, A. K. (2013). [Interoceptive inference, emotion, and the embodied self](https://doi.org/10.1016/j.tics.2013.09.007). *Trends in Cognitive Sciences, 17(11), 565–573*.
- <span id="ref-seth2016"></span>Seth, A. K., & Friston, K. J. (2016). [Active interoceptive inference and the emotional brain](https://doi.org/10.1098/rstb.2016.0007). *Philosophical Transactions of the Royal Society B, 371(1708), 20160007*.
- <span id="ref-shridhar2020"></span>Shridhar, M., Yuan, X., Côté, M.-A., Bisk, Y., Trischler, A., & Hausknecht, M. (2020). [ALFWorld: Aligning Text and Embodied Environments for Interactive Learning](https://arxiv.org/abs/2010.03768). *arXiv:2010.03768*.
- <span id="ref-wang2026a"></span>Wang, C., Gan, S., Hu, X., & Pan, L. (2026a). [The Between-Round Decision in Autonomous Research: An LLM Controller That Reads the Whole Trajectory](https://arxiv.org/abs/2611.22661). *arXiv:2611.22661*.
- <span id="ref-wang2026b"></span>Wang, Z., Liu, Z., Lin, M., et al. (2026b). [Language Models as AI Research World Models](https://arxiv.org/abs/2610.12235). *arXiv:2610.12235*.
- <span id="ref-wang2026c"></span>Wang, J., Guo, J., Xiang, Y., et al. (2026c). [EvoBelief: Falsifiable World Models for Self-Improving LLM Agents](https://arxiv.org/abs/2610.12789). *NeurIPS 2026 Workshop, arXiv:2610.12789*.
- <span id="ref-xu2026"></span>Xu, B., Dai, X., & Zhang, K. (2026). [Contextual Agentic Memory is a Memo, Not True Memory](https://arxiv.org/abs/2604.27707). *arXiv:2604.27707*.
- <span id="ref-yu2026"></span>Yu, H., Chen, Y., Zhao, Y., et al. (2026). [Co-Evolving Acting and Forecasting for Language Agents](https://arxiv.org/abs/2610.20597). *arXiv:2610.20597*.
