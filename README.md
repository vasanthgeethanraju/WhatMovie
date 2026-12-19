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
| **Discovery** | `@wmdiscovery` | `TODO` | Finds matching movies and where they stream, using TMDB. |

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

- `I love Rajinikanth and action movies, but my girlfriend prefers thrillers and realistic dramas. We have Netflix and Prime in the US.`
- `My husband likes westerns, my 10 year old son likes animation, and I like comedies. We have Disney+.`
- `My friend Priya wants a romcom, while I prefer Korean thrillers. We have Netflix.`
- `hi` (replies with an example of how to ask)

From another agent, send this as the text of a Chat Protocol message:

```json
{"request_id": "test-1", "text": "I like sci-fi, my wife likes romcoms. We have Hulu."}
```

The reply is JSON with `request_id`, `picks` and `message`, plus `error` if nothing could be recommended.

## Credits

Agents and work we purchased:

- **Painter** by milk (@santa_claus): movie night posters
- **Benchmark** by alistairbowieclark
- **MediaDirector** by clai74: production package, including the 30-second voiceover script
- **Santa's Slides** by siddharthhtyagi: PowerPoint deck

Powered by [ASI:One](https://asi1.ai), [Fetch.ai uAgents](https://fetch.ai) and [TMDB](https://www.themoviedb.org).

This product uses the TMDB API but is not endorsed or certified by TMDB.
