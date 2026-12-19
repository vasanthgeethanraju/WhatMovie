# WhatMovie?

**Tell it who's watching and what each person likes. Get the 5 fairest movies for tonight.**

WhatMovie? is a team of three AI agents on [Agentverse](https://agentverse.ai). You describe your group in plain English, and it finds movies on your streaming services, scores each one for every person, and explains why it fits.

## Who it's for

- **Couples, families and friend groups** who spend longer choosing a movie than watching it.
- **Apps and agents** that need a group decision. Send JSON and get ranked picks back.

## Why hire it

- **Fair to everyone:** movies are ranked by their *lowest* score in the group, so one person's favorite can't win if someone else would hate it.
- **Explains itself:** every pick has a reason for each person.
- **Watchable tonight:** it checks what is streaming on your services in your country.
- **Keeps working:** if the language model is overloaded, it retries, then falls back to keyword matching.

## The agents

| Agent | Handle | Address | Job |
|---|---|---|---|
| **WhatMovie? (Negotiator)** | `@wmnegotiator` | `agent1qd8lmsug24gr4h7aparajnwurchzfxhnejyt663x55w9qk0a2grqgvhtkcl` | The one you talk to. Scores the movies and picks the fairest 5. |
| **Taste Profiler** | `@wmtasteprofiler` | `agent1q2ttuaqstx8l0zvpu28576wlfhym7mq0mpv7rum6cf7xg8tzsjqvzjzat4w` | Turns your message into a taste profile for each person. |
| **Discovery** | `@wmdiscovery` | `agent1qdhvltmvsa5vfc9dh7ymkt30mdauesqux0xahg77jkl8aamw0vgz54g8zs3` | Finds matching movies and where they stream, using TMDB. |

Try it on ASI:One: https://asi1.ai/ai/agent1qd8lmsug24gr4h7aparajnwurchzfxhnejyt663x55w9qk0a2grqgvhtkcl

## How it works

```text
You -> Negotiator -> Taste Profiler -> Negotiator -> Discovery -> Negotiator -> You
                                                     (optional: Painter poster) ^
```

1. The **Negotiator** sends your message to the **Taste Profiler**, which returns each person's genres, actors, languages and dislikes.
2. It sends those profiles to **Discovery**, which returns movies with streaming details.
3. It scores up to 10 movies for each person and picks the 5 fairest.
4. If Painter is set up, it adds a movie night poster for the top pick.

**When something goes wrong**

- **ASI:One is overloaded or unreachable:** up to 3 retries, using the wait time it asks for (otherwise 3s, then 6s).
- **Retries fail:** keyword matching builds the profiles, and genre and language matching scores the movies. The reply says the matches are rough.
- **An agent doesn't answer:** after about 2 minutes, the Negotiator finishes the job itself.
- **Painter doesn't answer:** after about 40-60 seconds, the picks are sent without a poster.

## Run it

1. In Agentverse, create three hosted agents and paste one file into each: `tasteProfilerAgent.py`, `discoveryAgent.py` and `negotiatorAgent.py`.
2. Add these keys to each agent's `.env`:

   | Key | Taste Profiler | Discovery | Negotiator |
   |---|:---:|:---:|:---:|
   | `ASI1_API_KEY` | Yes | Yes | Yes |
   | `TMDB_API_KEY` (v3 key) | - | Yes | Yes |
   | `PROFILER_ADDRESS` | - | - | Yes |
   | `DISCOVERY_ADDRESS` | - | - | Yes |
   | `PAINTER_ADDRESS` | - | - | Optional |
   | `DIRECT_MODE` | - | - | Optional: `1` skips the other two agents |

3. Start all three agents, then chat with the Negotiator.

Never commit your API keys.

## Test it

Send these to the Negotiator:

- `I love Rajinikanth and action movies, but my girlfriend prefers romcoms and realistic dramas. Find five movies we would both enjoy tonight. We have Netflix and Prime.`

Edge cases:

- `Three friends: one only watches comedies, one hates subtitles, one loves Korean thrillers.` (a hard compromise)
- `What should we watch?` (too vague: asks for details with an example)
- `My partner and I like horror but nothing with gore.` (dislikes are respected)
- JSON call: `{"request_id": "test-1", "text": "I like comedies, my brother likes war movies"}` (answers in JSON and echoes test-1)

## Credits

Agents and work we purchased:

- Painter by milk (@santa_claus): movie night posters, wired into the Negotiator agent-to-agent (Runware images)
- Benchmark by @alistairbowieclark: stress-tested the Negotiator; passed 3 of 4 checks and found that animation-only viewers don't get animated picks (next fix)
- MediaDirector by @clai74: 30-second voiceover script and tagline "Stop searching. Start watching."
- Santa's Slides by @siddharthhtyagi: our 6-slide pitch deck

Powered by [ASI:One](https://asi1.ai), [Fetch.ai uAgents](https://fetch.ai) and [TMDB](https://www.themoviedb.org).

This product uses the TMDB API but is not endorsed or certified by TMDB.

## Roadmap

- Animated picks for animation-only viewers (found by Benchmark)
- Dislikes in the keyword fallback
- More countries and services
