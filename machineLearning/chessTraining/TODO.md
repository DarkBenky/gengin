# TODO

- [ ] merge the memory tables of all models with them then prune most of it and keep only the most important ones
    - [ ] maybe it woudl be nice to have script that will scan the machineLearning/chessTraining/wandb/... and automatically build this tables

- [ ] based on observations in wandb we could train more because the model did not finish improving ![alt text](images/image.png)

after training in pytorch we test if we can use it in our custom open cl implementation. if yes we can try to deploy it to vm where it will play against itself and we use genetic algorithm to improve performance.
also it would be nice to create some small python server that will show metric how is it improving how wrong is it compare to stockfish eval and also see the live game it plays against itself. this is not like super high priority project but just interesting experiment
