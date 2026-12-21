#!/usr/bin/env python
# -*- coding: utf-8 -*-
###########################################################
#               WARNING: Generated code!                  #
#              **************************                 #
# Manual changes may get lost if file is generated again. #
# Only code inside the [MANUAL] tags will be kept.        #
###########################################################

from flexbe_core import Behavior, Autonomy, OperatableStateMachine, Logger
from chess_robot_flexbe_states.compute_robot_move_state import ComputeRobotMoveState
from chess_robot_flexbe_states.detect_robot_side_state import DetectRobotSideState
from chess_robot_flexbe_states.execute_chess_move_state import ExecuteChessMoveState
from chess_robot_flexbe_states.drive_preset_state import DrivePresetState
from chess_robot_flexbe_states.observe_and_fuse_state import ObserveAndFuseState
from chess_robot_flexbe_states.wait_human_move_state import WaitHumanMoveState
# Additional imports can be added inside the following tags
# [MANUAL_IMPORT]

# [/MANUAL_IMPORT]


'''
Created on Sat Dec 19 2026
@author: Ahmed Ayman
'''
class PlayChessMatchSM(Behavior):
	'''
	Autonomous LIMO Pro + myCobot 280 Chess Match (Auto-detects Robot WHITE [ArUco 0,1] vs BLACK [ArUco 2,3]).
	Startup: Drive Observe Front -> Detect Robot Side via ArUco ->
	  - WHITE: Stockfish -> MoveIt Pick&Place -> Observe -> Wait Human Move -> Repeat
	  - BLACK: Wait Human WHITE Move -> Stockfish -> MoveIt Pick&Place -> Observe -> Repeat
	'''


	def __init__(self):
		super(PlayChessMatchSM, self).__init__()
		self.name = 'Play Chess Match'

		# parameters of this behavior
		self.add_parameter('settle_time', 2.0)
		self.add_parameter('max_occluded', 2)

		# references to used behaviors

		# Additional initialization code can be added inside the following tags
		# [MANUAL_INIT]

		# [/MANUAL_INIT]

		# Behavior comments:



	def create(self):
		# x:80 y:220, x:920 y:220
		_state_machine = OperatableStateMachine(outcomes=['finished', 'failed'])

		# Additional creation code can be added inside the following tags
		# [MANUAL_CREATE]

		# [/MANUAL_CREATE]


		with _state_machine:
			# x:60 y:20
			OperatableStateMachine.add('Detect_Side_Drive',
										DrivePresetState(preset='observe_front'),
										transitions={'arrived': 'Detect_Robot_Side', 'failed': 'failed'},
										autonomy={'arrived': Autonomy.Off, 'failed': Autonomy.Off})

			# x:320 y:20
			OperatableStateMachine.add('Detect_Robot_Side',
										DetectRobotSideState(timeout=12.0),
										transitions={'robot_white': 'Compute_Robot_Move', 'robot_black': 'Prepare_Live_View', 'failed': 'failed'},
										autonomy={'robot_white': Autonomy.Off, 'robot_black': Autonomy.Off, 'failed': Autonomy.Off})

			# x:60 y:120
			OperatableStateMachine.add('Compute_Robot_Move',
										ComputeRobotMoveState(),
										transitions={'move_ready': 'Execute_Robot_Move', 'game_over': 'finished', 'failed': 'failed'},
										autonomy={'move_ready': Autonomy.Off, 'game_over': Autonomy.Off, 'failed': Autonomy.Off},
										remapping={'move_uci': 'move_uci', 'move_steps': 'move_steps'})

			# x:320 y:120
			OperatableStateMachine.add('Execute_Robot_Move',
										ExecuteChessMoveState(step_timeout=600.0),
										transitions={'done': 'Drive_Observe_Front', 'failed': 'failed'},
										autonomy={'done': Autonomy.Off, 'failed': Autonomy.Off},
										remapping={'move_steps': 'move_steps'})

			# x:580 y:120
			OperatableStateMachine.add('Drive_Observe_Front',
										DrivePresetState(preset='observe_front'),
										transitions={'arrived': 'Prepare_Live_View', 'failed': 'failed'},
										autonomy={'arrived': Autonomy.Off, 'failed': Autonomy.Off})

			# x:580 y:240
			OperatableStateMachine.add('Prepare_Live_View',
										ObserveAndFuseState(reset_first=True, fuse_now=False, settle_time=self.settle_time, max_occluded=self.max_occluded, max_retries=2),
										transitions={'confident': 'Wait_Human_Move', 'occluded': 'Wait_Human_Move', 'failed': 'failed'},
										autonomy={'confident': Autonomy.Off, 'occluded': Autonomy.Off, 'failed': Autonomy.Off})

			# x:320 y:240
			OperatableStateMachine.add('Wait_Human_Move',
										WaitHumanMoveState(poll_period=1.0, allow_side=True, max_wait=0.0),
										transitions={'move_detected': 'Compute_Robot_Move', 'need_side_view': 'Fuse_Front_First', 'game_over': 'finished', 'failed': 'failed'},
										autonomy={'move_detected': Autonomy.Off, 'need_side_view': Autonomy.Off, 'game_over': Autonomy.Off, 'failed': Autonomy.Off})

			# x:80 y:330
			OperatableStateMachine.add('Fuse_Front_First',
										ObserveAndFuseState(reset_first=True, fuse_now=True, settle_time=1.0, max_occluded=self.max_occluded, max_retries=2),
										transitions={'confident': 'Drive_Observe_Left', 'occluded': 'Drive_Observe_Left', 'failed': 'failed'},
										autonomy={'confident': Autonomy.Off, 'occluded': Autonomy.Off, 'failed': Autonomy.Off})

			# x:80 y:430
			OperatableStateMachine.add('Drive_Observe_Left',
										DrivePresetState(preset='observe_left'),
										transitions={'arrived': 'Scan_Left', 'failed': 'failed'},
										autonomy={'arrived': Autonomy.Off, 'failed': Autonomy.Off})

			# x:300 y:430
			OperatableStateMachine.add('Scan_Left',
										ObserveAndFuseState(reset_first=False, fuse_now=True, settle_time=self.settle_time, max_occluded=self.max_occluded, max_retries=2),
										transitions={'confident': 'Wait_Human_Fused', 'occluded': 'Drive_Observe_Right', 'failed': 'failed'},
										autonomy={'confident': Autonomy.Off, 'occluded': Autonomy.Off, 'failed': Autonomy.Off})

			# x:520 y:430
			OperatableStateMachine.add('Drive_Observe_Right',
										DrivePresetState(preset='observe_right'),
										transitions={'arrived': 'Scan_Right', 'failed': 'failed'},
										autonomy={'arrived': Autonomy.Off, 'failed': Autonomy.Off})

			# x:740 y:430
			OperatableStateMachine.add('Scan_Right',
										ObserveAndFuseState(reset_first=False, fuse_now=True, settle_time=self.settle_time, max_occluded=self.max_occluded, max_retries=2),
										transitions={'confident': 'Wait_Human_Fused', 'occluded': 'Wait_Human_Fused', 'failed': 'failed'},
										autonomy={'confident': Autonomy.Off, 'occluded': Autonomy.Off, 'failed': Autonomy.Off})

			# x:320 y:530
			OperatableStateMachine.add('Wait_Human_Fused',
										WaitHumanMoveState(poll_period=1.0, allow_side=False, max_wait=6.0),
										transitions={'move_detected': 'Compute_Robot_Move', 'need_side_view': 'Drive_Observe_Front', 'game_over': 'finished', 'failed': 'failed'},
										autonomy={'move_detected': Autonomy.Off, 'need_side_view': Autonomy.Off, 'game_over': Autonomy.Off, 'failed': Autonomy.Off})


		return _state_machine


	# Private functions can be added inside the following tags
	# [MANUAL_FUNC]

	# [/MANUAL_FUNC]
