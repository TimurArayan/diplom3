import numpy as np
import matplotlib.pyplot as plt


"""
Cardiac Cycle class (Python).

@authors :  Ivan Konyukhov <konyukhovivan@yandex.ru>
@date : 2025-03-13
"""
#########################################################################################
#                          Cardiac Cycle class (Python)                                 #
#########################################################################################
class CirculatorySystem:
    '''
    Circulatory System class (Python)
    ...

    Attributes
    -------
       heart_rate (int): Heart rate [bpm], realistic values are from 30 to 320.
       systolic_pressure (float): Systolic pressure [mmHg], realistic values are from 30 to 480.
       diastolic_pressure (float): Diastolic pressure [mmHg], realistic values are from 30 to 400.
       mu (float): blood viscosity [Pa•s].
       beta (float): blood elastisity [Pa⁻¹].

    Methods
    -------
        ecg_graph(t:float):
            Function imitating ECG graph.
        arterial_pressure_graph(t:float):
            Function imitating arterial pressure graph.

    '''

    _heart_rate: int
    ''' Heart rate [bpm], realistic values are from 30 to 320.  '''

    _systolic_pressure: float
    ''' Systolic pressure [mmHg], realistic values are from 30 to 480.  '''

    _diastolic_pressure: float
    ''' Systolic pressure [mmHg], realistic values are from 30 to 400.  '''

    _mu: float
    ''' Blood viscosity [Pa•s] '''

    _beta: float
    ''' Blood elastisity [Pa⁻¹] '''

    def __init__(self, heart_rate = 75, systolic_pressure = 120.0, diastolic_pressure = 80.0, mu = 0.05, beta = 4.9e-9):
        ''' Initialization of the Cardiac Cycle.

        Args
        ----
            heart_rate (int): heart rate [bpm], realistic values are from 30 to 320.
            systolic_pressure (float): systolic pressure [mmHg], realistic values are from 30 to 480.
            diastolic_pressure (float): diastolic pressure [mmHg], realistic values are from 30 to 400.
            mu (float): blood viscosity [Pa•s]
            beta (float): blood elastisity [Pa⁻¹]
        '''
        self._heart_rate = heart_rate
        self._systolic_pressure = systolic_pressure
        self._diastolic_pressure = diastolic_pressure
        self._mu = mu
        self._beta = beta


    def _heart_beat(self, t: float) -> float:
       '''
       Function imitating ECG heart beats.

       Standard heart rate is 60 bpm.

       Args:
          t (float): Time moment [s] from -0.5 to 0.5.

       Returns:
          float: Heart beat ECG-value for the time moment t from -0.5 to 0.5.
       '''
       h1 = 25000 * (t + 0.05) * t * (t - 0.07) / (1 + np.power(20 * t, 10)) / np.power(2, np.power(2, 40 * t))
       h2 = 0.15 * np.power(2, -1600 * (t + 0.175) * (t + 0.175))
       h3 = 0.25 * np.power(2, -900 * (t - 0.2) * (t - 0.2))
       return h1 + h2 + h3

    def _normalized_heart_beat(self, t: float) -> float:
       '''
       Normalizing of the function _heart_rythm on input parameters.

       Heart rate is 75 bpm like for Cadiac Cycle.

       Args:
          t (float): Time moment [s] from 0 to 1.

       Returns:
          float: Heart beat ECG-value for the time moment t from 0 to 1.
       '''
        # Multiplication by 1.25 to extend period due to the transition
        # from 60 bpm from 75 bpm like in cardiac cycle.
        # Shift by 0.5875 to align with the cardiac cycle.
       return self._heart_beat(-0.58 + (t * 1.25))

    def ecg_graph(self, t:float) -> float:
        '''
        Function imitating ECG graph.

        Args:
            t (float): Time moment [s], any.

        Returns:
            float: Heart beat ECG-value for the time moment t.
        '''
        # calculating the duration of the period, seconds
        period = 60.0 / self._heart_rate
        # belongings to the certain period
        i = int(t / period)
        # time moment within the period
        t_recalc = (t - i * period) / period
        # returning the normalized value
        return self._normalized_heart_beat(t_recalc)


    def _arterial_pressure(self, t:float) -> float:
        '''
        Function imitating arterial pressure graph.

        Args:
            t (float): Time moment [s], within the period [0; 0.8].

        Returns:
            float: Arterial Pressure [mmHg] for the time moment t.
        '''
        # times got digitizing the point on arterial pressure graph
        times = np.array([0.0, 0.038, 0.069, 0.101, 0.134, 0.166, 0.175, 0.185, 0.2, 0.219, 0.242, 0.268,
            0.299, 0.322, 0.344, 0.361, 0.372, 0.389, 0.411, 0.435, 0.459, 0.489, 0.52, 0.549, 0.581, 0.613, 0.645,
            0.691, 0.731, 0.766, 0.8])

        # digitizeed arterial pressure values on the times
        p_values = np.array([85.664, 84.52, 83.377, 82.69, 81.275, 80.021, 86.036, 94.356, 101.904, 108.766,
            114.485, 118.602, 119.974, 118.831, 115.628, 110.825, 106.25, 108.766, 109.91, 109.681, 108.766, 106.708, 104.42,
            102.362, 100.074, 97.787, 95.728, 92.755, 89.781, 87.494, 85.664])

        # linear interpolation
        return np.interp(t, times, p_values)

    def _normalized_arterial_pressure(self, t:float) -> float:
        '''
        Function imitating arterial pressure graph.

        Args:
            t (float): Time moment [s], within the period [0; 1.0].

        Returns:
            float: Arterial Pressure [mmHg] for the time moment t.
        '''
        # delta pressure
        delta = self._systolic_pressure - self._diastolic_pressure

        # standard arterial pressures
        std_sys_pr = 120.0
        std_dias_pr = 80.0
        std_delta = std_sys_pr - std_dias_pr

        # recalculated time interval from [0; 1.0] to [0; 0.8] including time shift for the alignment.
        t_recalc = t * 0.8 - 0.2
        if (t_recalc <= 0.0):
            t_recalc += 0.8

        return self._diastolic_pressure + (self._arterial_pressure(t_recalc) - std_dias_pr) * delta / std_delta

    def arterial_pressure_graph(self, t:float) -> float:
        '''
        Function imitating arterial pressure graph.

        Args:
            t (float): Time moment [s], any.

        Returns:
            float: Arterial Pressure [mmHg] for the time moment t.
        '''
        # calculating the duration of the period, seconds
        period = 60.0 / self._heart_rate
        # belongings to the certain period
        i = int(t / period)
        # time moment within the period
        t_recalc = (t - i * period) / period

        return self._normalized_arterial_pressure(t_recalc)

    @property
    def heart_rate(self) -> int:
        ''' Heart rate [bpm]. '''
        return self._heart_rate

    @property
    def diastolic_pressure(self) -> float:
        ''' Diastolic pressure [mmHg]. '''
        return self._diastolic_pressure

    @property
    def systolic_pressure(self) -> float:
        ''' Systolic pressure [mmHg]. '''
        return self._systolic_pressure

    @property
    def mu(self) -> float:
        ''' Blood elastisity [Pa⁻¹]. '''
        return self._mu

    @property
    def beta(self) -> float:
        ''' Blood viscosity [Pa⁻¹]. '''
        return self._beta

    def __str__(self)-> str:
        ''' String representation of the Circulatory System. '''
        return f'Python Circulatory System:\n \t heart rate = {self._heart_rate},\n \t systolic pressure = {self._systolic_pressure}, \n \t diastolic pressure = {self.diastolic_pressure}, \n \t mu = {self._mu}, \n \t beta = {self._beta}.'


if __name__ == "__main__":
    card_cycl = CirculatorySystem()
    print(card_cycl)

    n_ar = 400
    t_ar = np.linspace(0.0, 1.0, n_ar)
    hb_ar = np.zeros(n_ar)
    p_ar = np.zeros(n_ar)

    for i in range(n_ar):
        hb_ar[i] = card_cycl.ecg_graph(t_ar[i])
        p_ar[i] = card_cycl.arterial_pressure_graph(t_ar[i])

    plt.plot(t_ar, hb_ar, '-r')
    plt.show()
    plt.plot(t_ar, p_ar, '-b')
    plt.show()