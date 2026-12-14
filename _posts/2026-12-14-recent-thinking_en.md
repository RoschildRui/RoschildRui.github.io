---
title: "Do Competitions Still Need Us?"
subtitle: "What quant research and a few AI agents taught me about picking teammates"
---

A few days ago, I sent a friend some competitions and side projects I thought he’d enjoy. He played around with them for a bit, and the next time we talked, a question came up.

**How many of these competitions still need a human in the loop?**

Some of these problems would have kept the two of us busy for months. Now we can hand one to an AI and get an elegant solution back in no time. Sometimes I read through it and think, how on earth did I miss that?

The funny thing is, a few days later, I still really want him to enter.

## In August, an AI built us a CSI 1000 combo

I’ve spent the second half of this year doing quant research at gim with Qibo and a friend who’s always competing in something. One of the things we do is combine a bunch of stock selection factors into a single signal. We call that a combo.

Back in October, I [wrote here](/thoughts/#t-20261009-2130) about how often I felt agents were jumping to conclusions when I asked them to analyze financial markets. There’s so little signal in all that noise, even with all the prior knowledge we can give them.

Letting an agent run its own experiments has been a very different experience. Once we figure out how to evaluate the results and keep it from gaming the evaluation, it can put together a surprisingly robust combo very quickly.

![Three cumulative excess return series for a CSI 1000 index enhancement strategy, June to December 2026](/img/in-post/2026-12-14-recent-thinking/figure1.png){: width="1700" height="658"}

Figure 1. Cumulative excess returns of the long leg in the CSI 1000 layer analysis. The chart starts in June, before the combo was built in August. [Full size](/img/in-post/2026-12-14-recent-thinking/figure1.png)
{: .meta}

The AI built the combo we were studying in Figure 1 back in August. There were humans in the loop. We’d tell it what had changed in the environment, which factors we’d added, or suggest an idea for modeling uncertainty. We left most of the work to the agent, including deciding what to try after each round.

We only gave it data from **2017 through 2024** for the entire research process. It never touched anything after 2024. What I cared most about was how it did in live trading in 2026. We already had a strategy running, and this combo picked up a sizable chunk of returns that our existing strategy was missing. That’s exactly the kind of incremental gain I love to see in a combo.

## Who do you call when the score stops moving?

In November, I entered Ubiquant’s infrastructure competition. The parts of these two charts that stuck with me were the stretches where the curves went almost flat.

![The team score near 4,950 on submission 59, with a red box around a long plateau](/img/in-post/2026-12-14-recent-thinking/figure2.png){: width="1874" height="496"}

Figure 2. Our 59th submission earned us just 7.2 more points. [Full size](/img/in-post/2026-12-14-recent-thinking/figure2.png)
{: .meta}

![A second score curve with an arrow pointing to submission 45, just before Gemini joined, followed by several small gains](/img/in-post/2026-12-14-recent-thinking/figure3.png){: width="2316" height="604"}

Figure 3. We were at 3,287.85 points before bringing in Gemini. You can see a few more steps up after that. [Full size](/img/in-post/2026-12-14-recent-thinking/figure3.png)
{: .meta}

Early on, almost anything we changed seemed to bump up the score. Later, GPT-6.2-Astra kept working diligently, trying one idea after another, but most of them barely moved the needle. On certain infrastructure problems involving H20 GPUs, Gemini Neon and Claude Opus sometimes seemed inexplicably less capable than usual.

So we’d break the problem up, give each model a piece that suited it, then put the useful ideas back together.

Of course, the models did the breaking up too. A lot of our work went into varying the prompts to get several ways of splitting up the same problem, then figuring out which model did well with which version. Sometimes I wonder if that happened to get us past limitations the models picked up during training. I don’t know for sure.

Somewhere along the way, I realized I was building a combo again. When I already have a very strong model, what I really want to know is **who can find those last few points it’s spent hours looking for?**

## Out of sample for whom?

A couple of days ago, we put OpenAI’s GPT-6.3-Astra straight onto our internal benchmark for fully automated factor discovery.

![Internal factor discovery results showing GPT-6.3-Astra’s top-5 out-of-sample Sharpe rising from 2.21 in round one to 3.32 in round five](/img/in-post/2026-12-14-recent-thinking/figure4.png){: width="2706" height="1112"}

Figure 4. December 13 evaluation. At each round, we select factors from all submissions up to that point. [Full size](/img/in-post/2026-12-14-recent-thinking/figure4.png)
{: .meta}

My favorite column in this table is the one that tracks performance round by round. The top-5 out-of-sample Sharpe for GPT-6.3-Astra went from 2.21 to 2.72, 3.07, 3.28 and finally 3.32. GPT-6.2-Astra finished at 3.08, and the task baseline was 2.47.

One of my biggest fears in quant research is spending weeks getting better and better results in sample, only to watch all that progress disappear out of sample. What excited me here was that every extra round improved the out-of-sample result too.

But **is our holdout set also a holdout set for the model?**

We can make sure our research code never feeds the agent data from that period. Could information about what happened during that time have already made its way into OpenAI’s training set as text, as tokens? I don’t know, and the table can’t tell me.

I think one promising way to make models smarter is cross-domain reinforcement learning at a very large scale. Combining factors in quant research and matching models to subproblems in an infrastructure competition turned out to involve a very similar question. Where can I find a little more value on top of what I already have? I wonder how many ideas a model could learn to combine on a problem it’s never seen if it encountered variations of that question across enough different fields.

## Where my time goes these days

On a more personal note, I’ve always loved the idea of a sweet, uncomplicated romance. Lately, though, I think I’d rather stay single for a while.

Two things take up most of my time these days. One is making money. The other is learning about new technology and getting to play with it.

When Qwen4-35B-A3B came out, for instance, I spent a lot of time using it in Claude Code. On the tasks I do regularly, it feels roughly as capable as last year’s Sonnet 4.5.

What amazes me is that this year, you can get that kind of intelligence running on your own machine with a single 5060 or 5070 and enough RAM or NVMe storage. You can get over 200 tokens per second on a single stream and a context window of a million tokens. To me, that’s a glimpse of what it means to make intelligence widely accessible.

It also got me thinking. If my friends and I all have easy access to really capable AI, and we’re all pretty good at using it, how do you decide who you’d like to work with the next time something important comes along?

## Connection is all you need?

I hear this a lot from friends and see it all over X and Xiaohongshu. If you want a key role at a big tech company or a chance to do core research, “Connection is all you need.”

There’s no shortage of advice on how to make those connections. Enter competitions. Publish papers. Get people with big followings to notice you. Network like crazy. Contribute to a well-known open-source project, or build something fun yourself and share it online.

Any of these might get someone with a say in hiring, or someone whose opinion carries weight on the team, to see your work and take an interest.

But there’s a sentence I think is often missing between “They’re doing interesting work” and “I’d recommend them for this job.”

**“I’ve worked with them. I know I can count on them.”**

It’s hard to pin down exactly how you earn that trust. Maybe you did a great job on something they asked you to do and came back with a direction they hadn’t thought of. Or maybe they never even mentioned a particular problem. You realized how much it mattered to the project and spent time digging into it. By the time it came up in conversation, you’d figured it out.

Take Figure 4. Suppose we’re looking for factors together and you get a Sharpe of 3.32. I’m thrilled. Then you come over and say, “Hang on. I’ve been thinking about what we’re calling out of sample here. Something might be off, and I’d like to check.” At that point, I’m already thinking I’d love to do another project with you.

Now that everyone can use AI, I’m especially curious about what someone does *after* the AI hands them a beautiful result. It’s hard to tell from a leaderboard. Spend a few days competing together, write a paper together, or maintain some code together, and you start to find out.

Here’s the little equation I’ve been turning over in my head lately.

> Big results = the connections that matter<br>
> = a chance to work together + reliability + character<br>
> = ideals + conscience

That last line is a bit of a leap. I’ve come to think that how much someone ultimately accomplishes has surprisingly little to do with how smart they are.

By **ideals**, I mean having something you badly want to make happen. Will you take the initiative? Do you feel a sense of urgency? When you hit a really hard problem, how determined are you to solve it?

By **conscience**, I mean doing the job properly even when you could game the metric and call it a day. Can you be sincere with people very different from you? When somebody needs a hand, will you share what you know?

It just struck me that when we were building the combo, we spent so much time figuring out how to stop the AI from gaming our evaluation. When I’m somebody’s teammate, I want to do work I can stand behind even when nobody’s checking.

So if my friend asks me again about fun competitions, I’ll probably send him a few more links. And this time I’ll add one more line.

**Want to team up?**
