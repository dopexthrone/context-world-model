# Context World Model

A research prototype for teaching a small model how to work with a Markdown wiki. Each article has a stable address, such as `RS.25`. The prototype turns the wiki into examples of finding articles, retrieving their text, placing new notes, and spotting gaps.

The repo has a data generator, a LoRA training script, and an evaluator for selected tasks. The question I want to test is whether stable addresses help a model find and use the right context.

## Generate examples

From the repository root, point the generator at a wiki you can use. See the [data format](data/format.md) for the article layout and example tasks.

```sh
python -m pip install pyyaml
python data/generate.py --wiki-path /path/to/wiki
```

The generator writes train and validation JSONL files under `data/generated/`. To run training on those files, set `data.train_file` and `data.val_file` in a copy of the [training config](train/config.yaml). The [evaluator](eval/evaluate.py) takes a merged model and a validation JSONL file.

## Notes

- [Research thesis](paper/THESIS.md)
- [Architecture](docs/ARCHITECTURE.md)

## License

Source-available, all rights reserved. See [LICENSE](LICENSE), [NOTICE](NOTICE), and [PROVENANCE](PROVENANCE.md) for the terms and attribution.
