# Replaced judgments

The first 22 judge batches let each judge read all 16 tasks before writing. A few judges then filed a judgment under the wrong task id. A check that compared each judgment's wording with its task found 10 likely mismatches. Those are `t*.txt` here, and they were judged again one task at a time.

Separately, every task in those batches that shared its prompt with another task in the same batch was judged again. Wording can't tell two answers to the same prompt apart, and a swap between them would move score from one model to the other. That covered 22 tasks (11 pairs); the earlier versions are `t*-twin.txt`.

The judgments in `../out/` are the ones the report uses. From batch 22 on, judges read one task, wrote its judgment, and only then read the next.
