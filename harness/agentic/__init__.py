"""Agentic harness (2026-11-24, branch agentic-harness): a model that fetches its own evidence with tools, edits a
copy of the tracking and stops by itself, instead of answering one fixed window in one turn.

  state.py   the tracking of one episode: the tracker's masks plus a log of typed edits (versions, undo)
  view.py    images of a region with outlines, track ids and a ruler in image pixels
  tools.py   the eight tools and the episode's bookkeeping (observation ids, budget)
  sam.py     SAM2 as a local service (it lives in another conda env than the chat client)
  loop.py    the chat loop for any OpenAI-style endpoint (vLLM, OpenRouter), writing the trajectory
  score.py   errors by cause of the whole field before and after an episode's edits

Everything is in image pixels (x right, y down) and absolute frame numbers; tracks keep the tracker's ids.
"""
