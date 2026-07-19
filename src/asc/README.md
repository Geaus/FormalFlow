# FormalFlow Source Package

This package implements LLM-based planning-IR generation, SMT-based plan
solving, independent result checking, structured solver feedback and IR repair,
trajectory collection, and evaluation. The import name remains `asc`.

The package is intentionally split by responsibility so that HSC and
TravelPlanner share the same LLM-to-IR-to-solver controller while using
domain-specific resource grounding and SMT encodings.
