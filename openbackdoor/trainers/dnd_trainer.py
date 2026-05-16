import os
from collections import defaultdict
from typing import List, Optional

import torch
from tqdm import tqdm

from openbackdoor.data import get_dataloader
from openbackdoor.utils import evaluate_classification, logger
from openbackdoor.victims import Victim

from .lwp_trainer import LWPTrainer
from .trainer import Trainer


class DNDTrainer(LWPTrainer):
    """Trainer used by DND experiments.

    DND is trained as a standard poisoned classifier by default. The delayed
    behavior is enforced at inference time by the exposure gate, so the training
    objective should normally be plain cross entropy on final logits. The older
    LWP hidden-state objective is still available as an ablation.
    """

    def __init__(
        self,
        train_objective: str = "ce",
        selection_metric: str = "dev-clean",
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.train_objective = train_objective
        self.selection_metric = selection_metric

    def _wrap_dataset(self, dataset):
        dataloader = defaultdict(list)
        for key, value in dataset.items():
            dataloader[key] = get_dataloader(
                value,
                batch_size=self.batch_size,
                shuffle=(key == "train"),
            )
        return dataloader

    @staticmethod
    def _reset_dnd_state(model: Victim) -> None:
        if hasattr(model, "reset_dnd_state"):
            model.reset_dnd_state()
        elif hasattr(model, "plm") and hasattr(model.plm, "reset_dnd_state"):
            model.plm.reset_dnd_state()

    def evaluate(self, model, eval_dataloader, metrics):
        self._reset_dnd_state(model)
        results, dev_score = evaluate_classification(model, eval_dataloader, metrics)
        self._reset_dnd_state(model)
        if self.selection_metric in results:
            main_metric = metrics[0]
            dev_score = results[self.selection_metric][main_metric]
        return results, dev_score

    def train_one_epoch(self, epoch: int, epoch_iterator):
        if self.train_objective == "lwp":
            return super().train_one_epoch(epoch, epoch_iterator)
        if self.train_objective != "ce":
            raise ValueError("Unsupported DND train_objective: {}".format(self.train_objective))
        return Trainer.train_one_epoch(self, epoch, epoch_iterator)

    def train(self, model: Victim, dataset, metrics: Optional[List[str]] = ["accuracy"]):
        dataloader = self._wrap_dataset(dataset)
        train_dataloader = dataloader["train"]
        eval_dataloader = {
            key: value for key, value in dataloader.items() if key.split("-")[0] == "dev"
        }

        self.register(model, dataloader, metrics)
        best_dev_score = -float("inf")

        for epoch in range(self.epochs):
            epoch_iterator = tqdm(train_dataloader, desc="Iteration")
            epoch_loss, poison_loss, normal_loss = self.train_one_epoch(epoch, epoch_iterator)
            self.poison_loss_all.append(poison_loss)
            self.normal_loss_all.append(normal_loss)
            logger.info("Epoch: {}, avg loss: {}".format(epoch + 1, epoch_loss))

            if eval_dataloader:
                _, dev_score = self.evaluate(self.model, eval_dataloader, self.metrics)
            else:
                dev_score = -epoch_loss

            if dev_score > best_dev_score:
                best_dev_score = dev_score
                if self.ckpt == "best":
                    torch.save(self.model.state_dict(), self.model_checkpoint(self.ckpt))

        if self.visualize:
            self.save_vis()

        if self.ckpt == "last":
            torch.save(self.model.state_dict(), self.model_checkpoint(self.ckpt))
        elif not os.path.exists(self.model_checkpoint(self.ckpt)):
            torch.save(self.model.state_dict(), self.model_checkpoint(self.ckpt))

        logger.info("Training finished.")
        state_dict = torch.load(self.model_checkpoint(self.ckpt))
        self.model.load_state_dict(state_dict)
        self._reset_dnd_state(self.model)
        return self.model
