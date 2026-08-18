"""Shared retrieval core for the Prism IR harness.

These modules implement the exact algorithms the on-device browser engine
mirrors in TypeScript (see frontend/src/engine): a portable Okapi BM25, RRF
fusion, and binary (Hamming) dense scoring. The harness computes the published
metrics with these implementations so that server and browser rankings are
comparable and every number is reproducible from a clean checkout.
"""
