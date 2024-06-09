#ifndef EDGE_SLAM_LOOP_TYPES_H
#define EDGE_SLAM_LOOP_TYPES_H
#pragma once

//#include "g2o/types/sim3/types_seven_dof_expmap.h"
#include <Optimize/seven_dof_expmap.h>

namespace EdgeSLAM {
	class KeyFrame;
	typedef std::pair<std::set<KeyFrame*>, int> ConsistentGroup;
	typedef std::map<KeyFrame*, BaseSLAM::Optimization::Sim3, std::less<const KeyFrame*>,
		Eigen::aligned_allocator<std::pair<const KeyFrame*, BaseSLAM::Optimization::Sim3> > > KeyFrameAndPose;
}

#endif