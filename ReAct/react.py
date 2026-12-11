from prompts import REACT_PROMPT

class ReAct:
    def __init__(self, llm, env, max_step=14):
        self.llm = llm
        self.env = env
        self.max_step = max_step
        self.prompt = REACT_PROMPT.rstrip() + "\n\n"

    def run(self, session_id, thinking=False):
        self.think_steps = 0
        self.action_steps = 0
        observation = self.env.reset(session_id)
        history = observation + "\n\nAction:"
        print("Observation: ", observation)
        for step in range(self.max_step):
            prompt = self.prompt + history[-(6400 - len(self.prompt)):]
            action = self.llm.generate(prompt, thinking=thinking).strip()
            if action.startswith("Action:"):
                action = action[7:].strip()
            print(f"\nStep {step + 1}")
            print("Action: ", action)
            if action.startswith("think[") and action.endswith("]"):
                self.think_steps += 1
            else:
                self.action_steps += 1
            observation, reward, done = self.env.step(action)
            print("Obvervation: ", observation)
            if "\n" in observation:
                history += f" {action}\nObservation: \n{observation}\n\nAction:"
            else:
                history += f" {action}\nObservation: {observation}\n\nAction:"
            if done:
                return reward
        return 0.0
