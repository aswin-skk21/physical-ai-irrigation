"""Continue training a base causal language model on document-level JSONL."""
import argparse
import hashlib
import json
from pathlib import Path


def read_corpus(path):
    documents, groups, seen = [], set(), set()
    for number, line in enumerate(path.read_text(encoding='utf-8').splitlines(), 1):
        row = json.loads(line)
        if not isinstance(row, dict) or set(row) != {'group', 'text'}:
            raise ValueError(f'{path}:{number}: expected group and text fields')
        group, text = row['group'], row['text']
        if any(not isinstance(value, str) or not value.strip() for value in (group, text)):
            raise ValueError(f'{path}:{number}: group and text must be nonempty strings')
        normalized = ' '.join(text.split())
        if normalized in seen:
            raise ValueError(f'{path}:{number}: duplicate document')
        seen.add(normalized)
        documents.append(text)
        groups.add(group.strip())
    if not documents:
        raise ValueError(f'{path}: empty corpus')
    return documents, groups, seen


def tokenize_documents(documents, tokenizer, length):
    blocks = []
    for document in documents:
        tokens = tokenizer.encode(document, add_special_tokens=False) + [tokenizer.eos_token_id]
        # Carry one context token across block boundaries so its successor is predicted.
        for offset in range(0, len(tokens) - 1, length - 1):
            blocks.append({'input_ids': tokens[offset:offset + length]})
    if not blocks:
        raise ValueError('Corpus has no next-token training examples')
    return blocks


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--train', type=Path, required=True)
    parser.add_argument('--validation', type=Path, required=True)
    parser.add_argument('--model', default='Qwen/Qwen3-0.6B-Base')
    parser.add_argument('--revision')
    parser.add_argument('--local-files-only', action='store_true')
    parser.add_argument('--output', type=Path)
    parser.add_argument('--validate-only', action='store_true')
    parser.add_argument('--sequence-length', type=int, default=512)
    parser.add_argument('--learning-rate', type=float, default=1e-5)
    parser.add_argument('--steps', type=int, default=8)
    parser.add_argument('--batch-size', type=int, default=1)
    parser.add_argument('--accumulation', type=int, default=4)
    parser.add_argument('--seed', type=int, default=42)
    parser.add_argument('--bf16', action='store_true')
    args = parser.parse_args()
    if min(args.steps, args.batch_size, args.accumulation) < 1 or args.sequence_length < 2:
        parser.error('Steps, batch size and accumulation must be positive, and sequence length >= 2')
    try:
        train, train_groups, train_text = read_corpus(args.train)
        validation, val_groups, val_text = read_corpus(args.validation)
        if train_groups & val_groups or train_text & val_text:
            raise ValueError('Train and validation must have disjoint groups and documents')
    except (ValueError, OSError) as error:
        parser.error(str(error))
    metadata = dict(
        model=args.model, revision=args.revision, seed=args.seed,
        train_documents=len(train), validation_documents=len(validation),
        train_groups=sorted(train_groups), validation_groups=sorted(val_groups),
        corpus_sha256={split: hashlib.sha256(path.read_bytes()).hexdigest()
                       for split, path in [('train', args.train), ('validation', args.validation)]},
    )
    print(json.dumps(metadata, indent=2), flush=True)
    if args.validate_only:
        return
    if args.output is None or args.output.exists():
        parser.error('Provide a new --output directory')

    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, Trainer, TrainingArguments, set_seed

    if not torch.cuda.is_available():
        parser.error('Training requires a CUDA GPU. Use --validate-only to check inputs on CPU.')
    if args.bf16 and not torch.cuda.is_bf16_supported():
        parser.error('The selected GPU does not support bf16')
    set_seed(args.seed)
    load_options = dict(revision=args.revision, local_files_only=args.local_files_only)
    tokenizer = AutoTokenizer.from_pretrained(args.model, **load_options)
    if tokenizer.eos_token_id is None:
        parser.error('The base tokenizer requires an EOS token')
    tokenizer.pad_token = tokenizer.pad_token or tokenizer.eos_token
    model = AutoModelForCausalLM.from_pretrained(args.model, **load_options)
    limit = getattr(model.config, 'max_position_embeddings', args.sequence_length)
    if args.sequence_length > limit:
        parser.error(f'Sequence length exceeds the model context limit ({limit})')
    model.config.use_cache = False

    def collate(features):
        batch = tokenizer.pad(features, return_tensors='pt', return_attention_mask=True)
        # Mask positions by attention so real EOS tokens remain prediction targets.
        batch['labels'] = batch['input_ids'].masked_fill(batch['attention_mask'] == 0, -100)
        return batch

    train_blocks = tokenize_documents(train, tokenizer, args.sequence_length)
    validation_blocks = tokenize_documents(validation, tokenizer, args.sequence_length)
    config = TrainingArguments(
        output_dir=str(args.output), max_steps=args.steps,
        learning_rate=args.learning_rate, per_device_train_batch_size=args.batch_size,
        per_device_eval_batch_size=args.batch_size, gradient_accumulation_steps=args.accumulation,
        gradient_checkpointing=True, bf16=args.bf16, seed=args.seed, report_to='none',
        logging_strategy='steps', logging_steps=1, save_strategy='no',
        eval_strategy='no', remove_unused_columns=False,
    )
    trainer = Trainer(model=model, args=config, processing_class=tokenizer,
                      train_dataset=train_blocks, eval_dataset=validation_blocks, data_collator=collate)
    before = trainer.evaluate()
    train_metrics = trainer.train().metrics
    after = trainer.evaluate()
    model.config.use_cache = True
    trainer.save_model(str(args.output / 'final'))
    if trainer.is_world_process_zero():
        metadata.update(
            resolved_revision=getattr(model.config, '_commit_hash', None),
            settings=config.to_dict(), train_blocks=len(train_blocks),
            validation_blocks=len(validation_blocks), before=before, after=after,
            train_metrics=train_metrics,
        )
        (args.output / 'run.json').write_text(json.dumps(metadata, indent=2) + '\n')


if __name__ == '__main__':
    main()
