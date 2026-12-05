# `user_tasks/` and `user_models/` files from earlier releases

Real files a researcher could have in a folder of their own, kept as they were (the
`.txt` ending keeps the formatters and linters off them; the test copies each to a
`.py`). `tests/tasks/test_user_surface_contract.py` loads each with today's loader and
trains it one epoch on the CPU.

| Fixture | What it is | How it was obtained |
|---|---|---|
| `v0.1.0_new_task.py.txt` | what `visionforge new-task fresh_task` wrote | the `scaffold_task("fresh_task")` of `git show v0.1.0:src/visionforge/tasks/scaffold.py`, run on today's tree. Releases `v0.1.0` to `v0.8.0` write this same text (the `v0.5.1` and `v0.8.0` scaffolds produce identical output) |
| `v0.9.0_new_task.py.txt` | what the command wrote from `v0.9.0` on | same, from `v0.9.0:src/visionforge/tasks/scaffold.py`; it is also what `v0.23.0` and `development` write |
| `v0.1.0_example_counting_task.py.txt` | the shipped example task | `git show v0.1.0:user_tasks/example_counting/task.py`; byte-identical in every tag up to `v0.23.0` and today |
| `v0.1.0_example_custom_model.py.txt` | the shipped example model | `git show v0.1.0:user_models/example_custom_model.py`; byte-identical in every tag up to `v0.23.0` and today |

There is no command that writes a model template: the template of a model is the shipped
example. Git holds no other generation of these files and no file a researcher wrote.

Do not edit these files.
