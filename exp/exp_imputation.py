from data_provider.data_factory import data_provider
from exp.exp_basic import Exp_Basic
from utils.tools import EarlyStopping, adjust_learning_rate, visual
from utils.metrics import metric
import torch
import torch.nn as nn
from torch import optim
import os
import time
import warnings
import numpy as np
from utils.HarmNorm import HarmNorm

import yaml
from utils.metrics_torch import create_metric_collector


warnings.filterwarnings('ignore')


class Exp_Imputation(Exp_Basic):
    def __init__(self, args):
        super(Exp_Imputation, self).__init__(args)

    def _build_model(self):
        model = self.model_dict[self.args.model].Model(self.args).float()

        if self.args.use_multi_gpu and self.args.use_gpu:
            model = nn.DataParallel(model, device_ids=self.args.device_ids)
        return model

    def _select_optimizer(self):
        model_optim = optim.Adam(self.model.parameters(), lr=self.args.learning_rate)
        return model_optim

    def _select_criterion(self):
        criterion = nn.MSELoss()
        return criterion

    def vali(self, vali_data, vali_loader, criterion):
        total_loss = []
        self.model.eval()
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(vali_loader):
                batch_x = batch_x.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)

                # random mask
                B, T, N = batch_x.shape
                """
                B = batch size
                T = seq len
                N = number of features
                """
                mask = torch.rand((B, T, N)).to(self.device)
                mask[mask <= self.args.mask_rate] = 0  # masked
                mask[mask > self.args.mask_rate] = 1  # remained
                inp = batch_x.masked_fill(mask == 0, 0)

                outputs = self.model(inp, batch_x_mark, None, None, mask)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, :, f_dim:]

                # add support for MS
                batch_x = batch_x[:, :, f_dim:]
                mask = mask[:, :, f_dim:]

                pred = outputs.detach()
                true = batch_x.detach()
                mask = mask.detach()

                if self.args.reconstruction_type == "imputation":
                    loss = criterion(pred[mask == 0], true[mask == 0])
                elif self.args.reconstruction_type == "autoencoder":
                    loss = criterion(pred[mask == 1], true[mask == 1])
                elif self.args.reconstruction_type == "full":
                    loss = criterion(pred, true)
                else:
                    raise NotImplementedError
                total_loss.append(loss.item())
        total_loss = np.average(total_loss)
        self.model.train()
        return total_loss

    def train(self, setting):
        train_data, train_loader = self._get_data(flag='train')
        vali_data, vali_loader = self._get_data(flag='val')
        test_data, test_loader = self._get_data(flag='test')

        path = os.path.join(self.args.checkpoints, setting)
        if not os.path.exists(path):
            os.makedirs(path)

        time_now = time.time()

        train_steps = len(train_loader)
        early_stopping = EarlyStopping(patience=self.args.patience, verbose=True)

        model_optim = self._select_optimizer()
        criterion = self._select_criterion()

        for epoch in range(self.args.train_epochs):
            iter_count = 0
            train_loss = []

            # Initialize HarmNorm loss function
            harmnorm = HarmNorm(
                alpha=self.args.harmnorm_alpha, beta=self.args.harmnorm_beta,
                gamma=self.args.harmnorm_gamma, norm=self.args.harmnorm_norm,
                decomp=self.args.harmnorm_decomp, thresh=self.args.harmnorm_thresh,
                wavelet=self.args.harmnorm_wavelet, wavelet_j=self.args.harmnorm_wavelet_j,
                use_harm=self.args.harmnorm_use_harm
            ).to(self.args.device)

            self.model.train()
            epoch_time = time.time()
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(train_loader):
                iter_count += 1
                model_optim.zero_grad()

                batch_x = batch_x.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)

                # random mask
                B, T, N = batch_x.shape
                mask = torch.rand((B, T, N)).to(self.device)
                mask[mask <= self.args.mask_rate] = 0  # masked
                mask[mask > self.args.mask_rate] = 1  # remained
                inp = batch_x.masked_fill(mask == 0, 0)

                outputs = self.model(inp, batch_x_mark, None, None, mask)

                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, :, f_dim:]

                # add support for MS
                batch_x = batch_x[:, :, f_dim:]
                mask = mask[:, :, f_dim:]

                filled_outputs = torch.zeros_like(outputs)
                filled_x = torch.zeros_like(batch_x)

                if self.args.reconstruction_type == 'imputation':
                    filled_outputs[mask == 0] = outputs[mask == 0]
                    filled_x[mask == 0] = batch_x[mask == 0]
                    loss = harmnorm(filled_outputs, filled_x) #+ criterion(outputs[mask == 0], batch_x[mask == 0])
                elif self.args.reconstruction_type == 'autoencoder':
                    filled_outputs[mask == 1] = outputs[mask == 1]
                    filled_x[mask == 1] = batch_x[mask == 1]
                    loss = harmnorm(filled_outputs, filled_x) #+ criterion(outputs[mask == 1], batch_x[mask == 1])
                elif self.args.reconstruction_type == 'full':
                    loss = harmnorm(outputs, batch_x)
                else:
                    raise NotImplementedError

                train_loss.append(loss.item())

                if (i + 1) % 100 == 0:
                    print("\titers: {0}, epoch: {1} | loss: {2:.7f}".format(i + 1, epoch + 1, loss.item()))
                    speed = (time.time() - time_now) / iter_count
                    left_time = speed * ((self.args.train_epochs - epoch) * train_steps - i)
                    print('\tspeed: {:.4f}s/iter; left time: {:.4f}s'.format(speed, left_time))
                    iter_count = 0
                    time_now = time.time()

                loss.backward()
                model_optim.step()

            print("Epoch: {} cost time: {}".format(epoch + 1, time.time() - epoch_time))
            train_loss = np.average(train_loss)
            vali_loss = self.vali(vali_data, vali_loader, criterion)
            test_loss = self.vali(test_data, test_loader, criterion)

            print("Epoch: {0}, Steps: {1} | Train Loss: {2:.7f} Vali Loss: {3:.7f} Test Loss: {4:.7f}".format(
                epoch + 1, train_steps, train_loss, vali_loss, test_loss))
            early_stopping(vali_loss, self.model, path)
            if early_stopping.early_stop:
                print("Early stopping")
                break
            adjust_learning_rate(model_optim, epoch + 1, self.args)

        best_model_path = path + '/' + 'checkpoint.pth'
        self.model.load_state_dict(torch.load(best_model_path))

        return self.model

    def test(self, setting, test=0):
        test_data, test_loader = self._get_data(flag='test')
        if test:
            print('loading model')
            self.model.load_state_dict(torch.load(os.path.join('./checkpoints/' + setting, 'checkpoint.pth')))

        preds = []
        trues = []
        masks = []
        folder_path = './test_results/' + setting + '/'
        if not os.path.exists(folder_path):
            os.makedirs(folder_path)

        self.model.eval()
        metric_collector = create_metric_collector(device=self.device)
        with torch.no_grad():
            for i, (batch_x, batch_y, batch_x_mark, batch_y_mark) in enumerate(test_loader):
                batch_x = batch_x.float().to(self.device)
                batch_x_mark = batch_x_mark.float().to(self.device)

                # random mask
                B, T, N = batch_x.shape
                mask = torch.rand((B, T, N)).to(self.device)
                mask[mask <= self.args.mask_rate] = 0  # masked
                mask[mask > self.args.mask_rate] = 1  # remained
                inp = batch_x.masked_fill(mask == 0, 0)

                # imputation
                outputs = self.model(inp, batch_x_mark, None, None, mask)

                # eval
                f_dim = -1 if self.args.features == 'MS' else 0
                outputs = outputs[:, :, f_dim:]

                # add support for MS 
                batch_x = batch_x[:, :, f_dim:]
                mask = mask[:, :, f_dim:]

                pred = outputs.detach().contiguous()
                true = batch_x.detach().contiguous()
                mask = mask.detach().contiguous()
                preds.append(pred)
                trues.append(true)
                masks.append(mask)

                if self.args.reconstruction_type in ["imputation", "full"]:
                    metric_collector.update(outputs[mask == 0], true[mask == 0])
                elif self.args.reconstruction_type == "autoencoder":
                    metric_collector.update(outputs[mask == 1], true[mask == 1])
                else:
                    raise NotImplementedError

                if self.output_vis or self.output_pred:
                    pred = outputs.cpu().numpy()
                    true = true.cpu().numpy()
                    mask = mask.cpu().numpy()

                    preds.append(pred)
                    trues.append(true)
                    masks.append(mask)


                if i % 20 == 0 and self.output_vis:
                    filled = true[0, :, -1].copy()
                    if self.args.reconstruction_type in ["imputation", "full"]:
                        filled = filled * mask[0, :, -1] + pred[0, :, -1] * (1 - mask[0, :, -1])
                    elif self.args.reconstruction_type == "autoencoder":
                        filled = filled * (1 - mask[0, :, -1]) + pred[0, :, -1] * mask[0, :, -1]
                    else:
                        raise NotImplementedError
                    visual(true[0, :, -1], filled, os.path.join(folder_path, str(i) + '.pdf'))


        if self.output_vis or self.output_pred:
            preds = np.concatenate(preds, 0)
            trues = np.concatenate(trues, 0)
            masks = np.concatenate(masks, 0)
            print('test shape:', preds.shape, trues.shape)

        # result save
        res_path = os.path.join(self.args.results, setting)
        os.makedirs(res_path, exist_ok=True)
        if self.writer is None:
            self.writer = self._create_writer(res_path)

        m = metric_collector.compute()
        mae, mse, rmse, mape, mspe, mre = m["mae"], m["mse"], m["rmse"], m["mape"], m["mspe"], m["mre"]
        self.writer.add_scalar(f'{self.args.pred_len}/test/mae', mae, self.epoch)
        self.writer.add_scalar(f'{self.args.pred_len}/test/mse', mse, self.epoch)
        self.writer.add_scalar(f'{self.args.pred_len}/test/rmse', rmse, self.epoch)
        self.writer.add_scalar(f'{self.args.pred_len}/test/mape', mape, self.epoch)
        self.writer.add_scalar(f'{self.args.pred_len}/test/mspe', mspe, self.epoch)
        self.writer.add_scalar(f'{self.args.pred_len}/test/mre', mre, self.epoch)
        self.writer.close()

        print('{}\t| mse:{}, mae:{}'.format(self.args.pred_len, mse, mae))
        log_path = "result_imputation.txt" if not self.args.log_path else self.args.log_path
        f = open(log_path, 'a')
        f.write(setting + "\n")
        f.write('mse:{}, mae:{}'.format(mse, mae))
        f.write('\n\n')
        f.close()

        np.save(os.path.join(res_path, 'metrics.npy'), np.array([mae, mse, rmse, mape, mspe, mre]))

        if self.args.output_pred:
            np.save(os.path.join(res_path, 'pred.npy'), preds)
            np.save(os.path.join(res_path, 'true.npy'), trues)
            np.save(os.path.join(res_path, 'mask.npy'), masks)

        if not test or not os.path.exists(os.path.join(res_path, 'config.yaml')):
            print('save configs')
            args_dict = vars(self.args)
            with open(os.path.join(res_path, 'config.yaml'), 'w') as yaml_file:
                yaml.dump(args_dict, yaml_file, default_flow_style=False)

        statistics = {
            'MAE': mae,
            'MSE': mse,
            'RMSE': rmse,
            'MAPE': mape,
            'MSPE': mspe,
            'MRE': mre
        }

        return statistics
