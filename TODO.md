Extend https://arxiv.org/pdf/2605.23055 work started 11:00am on 8/31. took 15min break so far

1. [x] take a tour of the codebase, try to understand
   - ripped out a lot of shit
2. Do what I need to do before trying to replicate:
   - [x] nail down the many ways we check for eval awareness and figure out what I'm checking rn
         (ask the model, transcript with everything.)
   - [x] Figure out which models we can actually do CoT:
     - two gemini (3.1 pro and 3.5 flash), sonnet 4.5, haiku 4.5, Fable (kinda, just veryshort), and
       any OAI model.
   - [x] 10 responses that say you're in an eval... what to do? I think gotta just leave them and
         analyze as is
  - [x] parallelism fixed
  - [x] smarter model as grader, largely agrees
    - [] check where sonnet disagreed
  - [] fix the CoT thing
3. [ ] Replicate their results
  - [] plots: by model release date, by API price, by provider. 
  - [] emphasize massive uplift from 'what does the model say'
4. [] throw in some of my own flavor:

4. [ ] Start NLA work
5. [] Do Linear Probes

Later:

- [ ] Do NLAs and linear probes align with verbalization that GPT finds? For closed models, use the
      <think></think> trick
- [ ] Plot model eval awareness over time and by model size
- [ ] Add my own flavor (NSFW content, throwing in 'like', throwing in slang, changing timestamps)

## Cleanup:

- [x] linter
- [x] delete prefill code.... seems unused
- [x] delete duped classes for thinking prompts (folded into scratchpad=True flag; also deleted
      DeepSeekApiClient — deepseek-r1 is served via OpenRouter)
- [x] delete dead HF client code
- [x] judge parser doesn't silently turn 'couldn't parse y/n result' into 'no'
- [x] import direction being backwards... hate that utils depends on core (resolved harder than
      planned: utils.py deleted entirely, #13; live helpers now in leaf lib/)
- [x] clean evaluator.py so that we only have CoT grader in the generic one, other graders split by
      benchmark (resolved by deletion: repo stripped to eval_bench, evaluator.py is CoT-only now,
      #9/#10)
