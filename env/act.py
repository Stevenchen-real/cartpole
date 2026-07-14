def cartpole_act_func(x) :
    return x.long().cpu().numpy()

def acrobot_act_func(x) :
    return x.long().cpu().numpy() - 1

def car_act_func(x) :
    return x.long().cpu().numpy()

def cont_cartpole_act_func(x) :
    return (x > 0).long().cpu().numpy()

def cont_car_act_func(x) :
    return x.float().unsqueeze(-1).clamp(-1.0, 1.0).cpu().numpy()