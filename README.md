# Part 3 · Can a language model write a game controller?

We tested Astra in two roles. As a weight editor, it proposed changes to the output layer of a trained PPO controller. As a weight generator, it received the game specification and network dimensions and wrote every weight and bias from scratch.

## 1. Astra versus PPO

Each value is the mean episode return. Higher is better within a game. Each experiment evaluated Astra and PPO on the same starting seeds. Compare the two 10-seed columns for editing and the two 30-seed columns for generation.

| Environment | PPO (10 seeds) | Astra edit (10 seeds) | PPO (30 seeds) | Astra from scratch (30 seeds) |
|---|---:|---:|---:|---:|
| CartPole-v1 | 500.00 | 500.00 | 500.00 | 500.00 |
| Acrobot-v1 | −80.10 | −80.10 | −86.50 | −103.70 |
| LunarLander-v3 | 230.47 | 218.59 | — | — |
| InvertedPendulum-v5 | 1,000.00 | 1,000.00 | 1,000.00 | 1,000.00 |
| Reacher-v5 | −9.22965 | −9.22898 | −9.35 | −10.78 |

The editor tied PPO on three games. On LunarLander, the edit reduced the mean return by 11.88. On Reacher, it increased the mean by only 0.00067 across these ten seeds. The assignment calls for a sixth game only if Astra wins all five, so these results settle that condition.

From scratch, Astra matched PPO on both balance tasks and scored lower on Acrobot and Reacher. LunarLander has no from-scratch run. Each of the four saved runs includes the prompt, Astra’s response and the paired episode returns. [Inspect the four runs](ppo_part3/strict/runs/full-four/)

## 2. Weight generation as a one-step RL environment

Qwen acts once per task by generating the parameters of a controller. The generated controller then acts at every simulator step. For example, in CartPole, Qwen supplies the weights once and the controller repeatedly chooses whether to push the cart left or right.

```mermaid
flowchart TD
    O["Observation: game rules, observation and action spaces, network shapes"] --> A["Qwen samples all controller weights and biases"]
    A --> V{"Valid tensor names, shapes and values?"}
    V -->|Yes| G["Load the controller and run episodes on training seeds"]
    G --> R["Reward: mean episode return"]
    V -->|No| P["Reward: invalid-output penalty"]
    R --> E["End the weight-generation task"]
    P --> E
```

In this proposed design, training examples specify the task, architecture and rollout seeds. Separate evaluation seeds measure how a generated controller performs from new starting conditions.

## 3. Qwen trainer

**Implemented supervised step.** The PyTorch trainer loads Qwen2.5-7B-Instruct with rank-8 LoRA adapters. The smoke-test dataset contains eight training and four evaluation instruction–answer pairs. On an H100, one optimizer step produced a training loss of **5.8811** and changed **224 adapter tensors**. [Trainer](ppo_part3/trainer/train.py) · [Dataset](ppo_part3/trainer/data/) · [H100 run configuration](ppo_part3/modal_trainer_debug.py)

```text
batch = encode(instruction, target_answer)
loss = model(batch).loss
loss.backward()
clip_gradient_norm(model, 1.0)
optimizer.step()
save_adapter(model)
```

**Proposed game-reward step.** The remaining milestone is to verify one end-to-end update using the return earned by a Qwen-generated controller. The supervised loss above measures prediction of the target answer. Game returns on held-out seeds would measure controller quality.

```text
task = sample_training_task()
tokens, old_log_probs = qwen.sample_weights(task)
reward = validate_and_evaluate(tokens, task)
advantage = reward - value(task)
new_log_probs = qwen.score(task, tokens)
loss = clipped_ppo_loss(new_log_probs, old_log_probs, advantage)
update_adapter_and_value_head(loss, value_target=reward)
evaluate_generated_controllers_on_held_out_seeds()
```
