import torch
import torch.nn.functional as F
from agents import GenericACAgent


class ActorCriticAgent(GenericACAgent):
    def __init__(self, *args, use_target=True, **kwargs):
        super().__init__(*args, **kwargs)
        self.use_target = use_target

    def update_actor(self, obs):
        dist = self.actor(obs)
        # The .rsample() is used to sample using the reparameterization trick to allow for backpropagation
        action = dist.rsample()
        log_prob = dist.log_prob(action).sum(-1, keepdim=True)
        #========== TODO: start ==========
        # Implement the actor update
        # Compute the Q values of the action using self.critic(obs, action). In this case it is a single instead of
        # double Q function so you do not need to take a minimum.
        # The policy loss is the mean over the negative Q values i.e we want to maximize the Q values

        actor_Q = self.critic(obs , action)
        actor_loss = -actor_Q.mean()
        
        #========== TODO: end ==========
        # optimize the actor
        self.actor_optimizer.zero_grad()
        actor_loss.backward()
        self.actor_optimizer.step()
        return actor_loss.item(), 0, 0

    def update_critic(self, obs, action, reward, next_obs, not_done_no_max):
        #========== TODO: start ==========
        # Train the single Q function:
        # Hint: Step 1: Compute current Q predictions using the obs and action and self.critic()
        # Hint: Step 2: Compute q targets using reward + critic_target * not_done_no_max for next_obs and
        # next actions sampled from the current policy. Use torch.no_grad() for this step to disable
        # gradient flow to the critic_target and the actor.
        # Hint: Step 3: Compute Bellman error as mean squared error between q_predictions and q_targets
       
        with torch.no_grad():
            next_dist   = self.actor(next_obs)
            next_action = next_dist.rsample()
            # based on use_target to choose 
            if self.use_target:
                next_Q = self.critic_target(next_obs, next_action)
            else:
                next_Q = self.critic(next_obs, next_action)
            target_Q = reward + not_done_no_max * self.discount * next_Q
 
        q_pred      = self.critic(obs, action)
        critic_loss = F.mse_loss(q_pred, target_Q)
        #========== TODO: end ==========
        self.critic_optimizer.zero_grad()
        critic_loss.backward()
        self.critic_optimizer.step()
        return critic_loss.item()