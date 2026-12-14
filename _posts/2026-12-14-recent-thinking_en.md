---
title: "Fast and Slow"
---

> GPT-6.3-Astra and the even more capable models that follow will change our world both very quickly and very slowly.
>
> So quickly that we may look back on a perfectly ordinary day and realize it marked the end of an era.
>
> So slowly that while we wait for an era to end, a part of our youth slips by unnoticed.
>
> I think we need to be ready. If there’s no work left that needs a human to do it, what gives our lives meaning?
>
> Still, two things at the heart of what makes us human must remain unchanged.
>
> Our **ideals**. Our **conscience**.

A few days ago, I recommended some competitions and projects to a friend for him to play around with. After a few days, we got to talking about a question. **Do a lot of competitions these days still need people?**

For many of the hard problems that used to take us months to solve, AI can now come up with very clever, very beautiful solutions in very little time.

---

I’ve spent the second half of this year at gim doing quant combo research with Dr. Qi Liu and a friend who’s always entering competitions.

What we’ve found is that these days, once we’ve decided how to evaluate the combo and how to keep the AI from gaming the evaluation, it can come up with a very robust combo very quickly. Take the CSI 1000 index enhancement combo in Figure 1, for example.

![Three cumulative excess return series for a CSI 1000 index enhancement strategy, June to December 2026](/img/in-post/2026-12-14-recent-thinking/figure1.png){: width="1700" height="658"}

Figure 1. The chart shows cumulative excess returns on the long side of the layer analysis. [Full size](/img/in-post/2026-12-14-recent-thinking/figure1.png)
{: .meta}

The AI actually built this combo automatically back in August. There was some human involvement, but mostly we were telling it what had changed in the environment, what factors we’d added, and what we could try in terms of modeling uncertainty.

During the research process, the combo only used data from 2017 to 2024. It didn’t touch any data after 2024. But when we compare its live performance in 2026 with that of our existing live strategy, we see a very large residual gain.

---

In November, I took part in an infrastructure competition organized by Ubiquant. We found that on a lot of hard infrastructure problems, having multiple agents work together brings diversity, which in turn can lead to pretty considerable residual gains, as shown in Figures 2 and 3.

![The team score near 4,950 on submission 59, with a red box around a long plateau](/img/in-post/2026-12-14-recent-thinking/figure2.png){: width="1874" height="496"}

Figure 2 [Full size](/img/in-post/2026-12-14-recent-thinking/figure2.png)
{: .meta}

![A second score curve with an arrow pointing to submission 45, just before Gemini joined, followed by several small gains](/img/in-post/2026-12-14-recent-thinking/figure3.png){: width="2316" height="604"}

Figure 3 [Full size](/img/in-post/2026-12-14-recent-thinking/figure3.png)
{: .meta}

These days, more of our effort goes into figuring out the particular characteristics of different tasks and different models, and how to bring them together.

For example, we’ve found that Gemini Neon and Claude Opus seem to get inexplicably “dumber” on some H20 infrastructure problems. GPT-6.2-Astra will keep diligently working on them, but most of the time it can’t come up with anything that makes much of a difference either.

At that point, we need to break the original problem down into problems better suited to different models. Of course, the language models do the breaking down too. We humans provide prompts to keep trying different ways of splitting up the problem and getting different models to work on it.

In a way, I think this also gets around some of the implicit limitations that may have arisen during training.

---

A couple of days ago, OpenAI released its latest model, GPT-6.3-Astra. We immediately tested it on our internal benchmark for fully automated factor discovery, as shown in Figure 4.

![Internal factor discovery results showing GPT-6.3-Astra’s top-5 out-of-sample Sharpe rising from 2.21 in round one to 3.32 in round five](/img/in-post/2026-12-14-recent-thinking/figure4.png){: width="2706" height="1112"}

Figure 4 [Full size](/img/in-post/2026-12-14-recent-thinking/figure4.png)
{: .meta}

You can see that the factors this model comes up with over successive iterations continue to have a very large advantage in out-of-sample generalization. It’s also possible, though, that some of our out-of-sample data made its way into OpenAI’s training data in the form of tokens.

I think improving intelligence requires cross-domain RL on a very large scale, bringing together possibilities from different fields.

---

Another thing I’ve been thinking about is how I feel about love.

I’ve always really looked forward to having a pure, simple, sweet relationship. But right now, I feel like I’m better off staying single.

For now, the main consumers of my time are still making money and learning about and trying out new technology.

Since Qwen4-35B-A3B came out, I’ve spent a lot of time trying it out in Claude Code. I’d say it’s roughly at the level of last year’s Sonnet 4.5.

And now all we need is a single 5060 or 5070 graphics card, with enough RAM or NVMe SSD storage, to get over 200 tokens per second on a single stream and a 1M context window.

On some level, this is what making intelligence available to everyone looks like.

---

A lot of my friends, and a lot of people on social platforms like X and Xiaohongshu, say that if you want to work at a big tech company, if you want a key position, if you want to do core research, **Connection is all you need**.

There are all sorts of ways to make those connections. Enter competitions, write papers, try the “big follower” theory, do a crazy amount of networking, contribute to well-known open-source projects, or just build an interesting open-source project of your own and promote it on social media.

As I understand it, the point of making a connection is to get someone who has authority in a key position, or someone with a certain amount of informal influence, to see what you’ve done and take an interest in it.

But if you actually want them to recommend you for a key position or a core research role, I think there’s something we all tend to overlook a little. **How do you get them to believe they can count on you?**

What makes someone come across as reliable is a pretty mysterious thing.

Maybe they gave you something to do, you did it perfectly, and you also came up with a new direction or a new way to solve the problem.

Or maybe there were things they never mentioned that were very relevant to the project, and you took the time to look into them carefully and thoroughly.

That sense that someone is reliable comes from having worked together. Without competitions, papers you’ve coauthored, or some collaboration on an open-source project, it’s hard to get that experience of working together.

These days, everyone’s pretty good at using AI. How do you get someone in a key position to see what you do differently with AI and, in the course of working with you, really get a feel for the quality of what you produce using AI or working alongside it? I think that’s also key to making a connection.

So the way I see it,

> Big results = the connections that matter<br>
> = a chance to work together + reliability + character<br>
> = ideals + conscience

![A red apple labeled “大结果” (“big results”), a pun on the Chinese word for fruit](/img/in-post/2026-12-14-recent-thinking/figure5.png){: width="144" height="140" style="display: block; margin: 0 auto;"}

In other words, I think success has very little to do with how smart a person is. What matters is whether they have **ideals**, whether they have a strong sense of initiative, whether they feel that time is of the essence, and whether they’re determined to solve the problem.

Whether they have a **conscience**. Whether they can resist gaming the system and make sure they do quality work, whether they can talk sincerely with all kinds of people, whether they can use what they know to help people in need, and so on.
